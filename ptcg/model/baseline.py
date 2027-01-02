"""Modular Set-Pooled Policy-Value Baseline Network (matches docs/assets/baseline_architecture.png)."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import linen as nn

from ptcg.model.common import (
    SharedVocabEmbeddings,
    VocabConfig,
    make_safe_mask,
    masked_last,
    masked_max,
    masked_mean,
)


@dataclass(frozen=True, slots=True)
class BaselineModelConfig:
    """Configuration for BaselinePolicyValueNet, including vocab sizes and ablation toggles."""

    # Vocabulary sizes & embedding dimensions
    card_vocab_size: int = 2048
    attack_vocab_size: int = 2048
    select_type_vocab_size: int = 12
    select_context_vocab_size: int = 64
    option_type_vocab_size: int = 20
    area_vocab_size: int = 16
    slot_vocab_size: int = 64
    energy_type_vocab_size: int = 16
    log_type_vocab_size: int = 32

    d_model: int = 256
    card_emb_dim: int = 64
    attack_emb_dim: int = 32
    small_emb_dim: int = 16
    zone_dim: int = 128
    trunk_layers: int = 2
    dropout_rate: float = 0.1
    option_scorer: str = "mlp"          # "dot" | "mlp" | "attn_mlp"
    option_attn_heads: int = 4
    opp_event_value_scale: float = 400.0

    # Feature / architecture ablation toggles
    use_board: bool = True
    use_hand: bool = True
    use_discards: bool = True
    use_deck_tracker: bool = True
    use_opp_events: bool = True
    share_card_embedding: bool = True

    def __post_init__(self) -> None:
        if self.option_scorer not in ("dot", "mlp", "attn_mlp"):
            raise ValueError(
                f"option_scorer must be 'dot', 'mlp', or 'attn_mlp', got {self.option_scorer!r}"
            )
        if self.d_model < 1 or self.zone_dim < 1:
            raise ValueError("d_model and zone_dim must be >= 1")
        if self.trunk_layers < 0:
            raise ValueError("trunk_layers must be >= 0")
        if self.option_scorer == "attn_mlp" and self.d_model % self.option_attn_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by option_attn_heads ({self.option_attn_heads})"
            )

    def to_vocab_config(self) -> VocabConfig:
        return VocabConfig(
            card_vocab_size=self.card_vocab_size,
            attack_vocab_size=self.attack_vocab_size,
            select_type_vocab_size=self.select_type_vocab_size,
            select_context_vocab_size=self.select_context_vocab_size,
            option_type_vocab_size=self.option_type_vocab_size,
            area_vocab_size=self.area_vocab_size,
            slot_vocab_size=self.slot_vocab_size,
            energy_type_vocab_size=self.energy_type_vocab_size,
            log_type_vocab_size=self.log_type_vocab_size,
            card_emb_dim=self.card_emb_dim,
            attack_emb_dim=self.attack_emb_dim,
            small_emb_dim=self.small_emb_dim,
        )


class _ResidualMLPBlock(nn.Module):
    """Pre-Norm Residual MLP block for the state fusion trunk."""

    dim: int
    dropout_rate: float

    @nn.compact
    def __call__(self, x: jax.Array, deterministic: bool = True) -> jax.Array:
        # x: [B, dim]
        h = nn.LayerNorm()(x)
        h = nn.silu(nn.Dense(self.dim)(h))
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        h = nn.Dense(self.dim)(h)
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        return x + h                                                            # [B, dim]


class BaselinePolicyValueNet(nn.Module):
    """Modular Set-Pooled Policy & Auxiliary Value baseline network for PTCG."""

    cfg: BaselineModelConfig = BaselineModelConfig()

    @nn.compact
    def __call__(
        self,
        obs: dict[str, jax.Array],
        options: dict[str, jax.Array],
        deterministic: bool = True,
    ) -> dict[str, jax.Array]:
        cfg = self.cfg
        emb = SharedVocabEmbeddings(
            vocab=cfg.to_vocab_config(),
            share_card_embedding=cfg.share_card_embedding,
            name="shared_vocab",
        )

        # ------------------------------------------------------------------
        # 1. Global context encoder -> h_global [B, d_model]
        # ------------------------------------------------------------------
        gc = obs["global_cats"]                                                 # [B, 5]
        g_in = jnp.concatenate(
            [
                obs["global_scalars"].astype(jnp.float32),                      # [B, 27]
                emb.select_type(gc[:, 0]),                                      # [B, 16]
                emb.select_ctx(gc[:, 1]),                                       # [B, 16]
                emb.card(gc[:, 2]),                                             # [B, 64] stadium
                emb.card(gc[:, 3]),                                             # [B, 64] effect
                emb.card(gc[:, 4]),                                             # [B, 64] contextCard
                (obs["min_counts"].astype(jnp.float32) * 0.25)[:, None],        # [B, 1]
                (obs["max_counts"].astype(jnp.float32) * 0.25)[:, None],        # [B, 1]
            ],
            axis=-1,
        )                                                                       # [B, 253]
        h_global = nn.silu(nn.Dense(cfg.d_model)(nn.LayerNorm()(g_in)))
        h_global = nn.Dense(cfg.d_model)(h_global)                              # [B, d_model]
        zone_vectors: list[jax.Array] = [h_global]

        # ------------------------------------------------------------------
        # 2. Board Pokémon encoder (Ablatable) -> board_vec [B, d_model]
        # ------------------------------------------------------------------
        if cfg.use_board:
            pkm_ids = obs["pkm_card_ids"]                                       # [B, 18]
            tool_ids = obs["pkm_tool_ids"]                                      # [B, 18]
            pkm_feats = obs["pkm_feats"].astype(jnp.float32)                    # [B, 18, 23]
            pkm_mask = obs["pkm_mask"]                                          # [B, 18]
            bsz, n_slots = pkm_ids.shape
            half = n_slots // 2

            slot_pos = nn.Embed(n_slots, cfg.small_emb_dim, name="pkm_slot_pos")(
                jnp.arange(n_slots, dtype=jnp.int32)
            )[None, :, :]                                                       # [1, 18, 16]
            slot_pos = jnp.broadcast_to(slot_pos, (bsz, n_slots, cfg.small_emb_dim))

            pkm_in = jnp.concatenate(
                [emb.card(pkm_ids), emb.card(tool_ids), pkm_feats, slot_pos],
                axis=-1,
            )                                                                   # [B, 18, 167]
            pkm_tok = nn.silu(nn.Dense(cfg.zone_dim)(nn.LayerNorm()(pkm_in)))
            pkm_tok = nn.Dense(cfg.zone_dim)(pkm_tok)                           # [B, 18, zone_dim]

            self_active = pkm_tok[:, 0, :] * pkm_mask[:, 0:1].astype(jnp.float32)
            self_bench_mean = masked_mean(pkm_tok[:, 1:half, :], pkm_mask[:, 1:half])
            self_bench_max = masked_max(pkm_tok[:, 1:half, :], pkm_mask[:, 1:half])

            opp_active = pkm_tok[:, half, :] * pkm_mask[:, half : half + 1].astype(jnp.float32)
            opp_bench_mean = masked_mean(pkm_tok[:, half + 1 :, :], pkm_mask[:, half + 1 :])
            opp_bench_max = masked_max(pkm_tok[:, half + 1 :, :], pkm_mask[:, half + 1 :])

            board_pool = jnp.concatenate(
                [
                    self_active,
                    self_bench_mean,
                    self_bench_max,
                    opp_active,
                    opp_bench_mean,
                    opp_bench_max,
                ],
                axis=-1,
            )                                                                   # [B, 6 * zone_dim]
            board_vec = nn.silu(nn.Dense(cfg.d_model)(nn.LayerNorm()(board_pool)))
            zone_vectors.append(board_vec)

        # ------------------------------------------------------------------
        # 3. Hand encoder (Ablatable) -> hand_vec [B, zone_dim]
        # ------------------------------------------------------------------
        if cfg.use_hand:
            hand_tok = nn.silu(nn.Dense(cfg.zone_dim)(emb.card(obs["hand_card_ids"])))  # [B, 24, zone_dim]
            hand_pool = jnp.concatenate(
                [
                    masked_mean(hand_tok, obs["hand_mask"]),
                    masked_max(hand_tok, obs["hand_mask"]),
                ],
                axis=-1,
            )                                                                   # [B, 2 * zone_dim]
            zone_vectors.append(nn.silu(nn.Dense(cfg.zone_dim)(nn.LayerNorm()(hand_pool))))

        # ------------------------------------------------------------------
        # 4. Self & Opponent Discard encoders (Ablatable) -> disc_vec [B, zone_dim]
        # ------------------------------------------------------------------
        if cfg.use_discards:
            disc_proj = nn.Dense(cfg.zone_dim, name="discard_card_proj")
            self_disc_tok = nn.silu(disc_proj(emb.card(obs["self_discard_ids"])))       # [B, 60, zone_dim]
            opp_disc_tok = nn.silu(disc_proj(emb.card(obs["opp_discard_ids"])))         # [B, 60, zone_dim]
            disc_pool = jnp.concatenate(
                [
                    masked_mean(self_disc_tok, obs["self_discard_mask"]),
                    masked_max(self_disc_tok, obs["self_discard_mask"]),
                    masked_mean(opp_disc_tok, obs["opp_discard_mask"]),
                    masked_max(opp_disc_tok, obs["opp_discard_mask"]),
                ],
                axis=-1,
            )                                                                   # [B, 4 * zone_dim]
            zone_vectors.append(nn.silu(nn.Dense(cfg.zone_dim)(nn.LayerNorm()(disc_pool))))

        # ------------------------------------------------------------------
        # 5. Unseen Deck Tracker encoder (Ablatable) -> deck_vec [B, zone_dim]
        # ------------------------------------------------------------------
        if cfg.use_deck_tracker:
            deck_cnts = jnp.maximum(obs["deck_card_counts"].astype(jnp.float32), 0.0)   # [B, 32]
            deck_in = jnp.concatenate(
                [emb.card(obs["deck_card_ids_seq"]), deck_cnts[..., None]],
                axis=-1,
            )                                                                   # [B, 32, 65]
            deck_tok = nn.silu(nn.Dense(cfg.zone_dim)(deck_in))                 # [B, 32, zone_dim]
            weights = jnp.where(obs["deck_mask"], deck_cnts, 0.0)[..., None]    # [B, 32, 1]
            deck_wmean = (deck_tok * weights).sum(axis=1) / jnp.maximum(weights.sum(axis=1), 1.0)
            deck_max = masked_max(deck_tok, obs["deck_mask"])
            deck_pool = jnp.concatenate([deck_wmean, deck_max], axis=-1)        # [B, 2 * zone_dim]
            zone_vectors.append(nn.silu(nn.Dense(cfg.zone_dim)(nn.LayerNorm()(deck_pool))))

        # ------------------------------------------------------------------
        # 6. Rolling Opponent Events encoder (Ablatable) -> ev_vec [B, zone_dim]
        # ------------------------------------------------------------------
        if cfg.use_opp_events:
            ev_cats = obs["opp_event_cats"]                                     # [B, E, 6]
            ev_mask = obs["opp_event_mask"]                                     # [B, E]
            bsz, n_ev, _ = ev_cats.shape
            ev_pos = nn.Embed(n_ev, cfg.small_emb_dim, name="opp_event_pos")(
                jnp.arange(n_ev, dtype=jnp.int32)
            )[None, :, :]
            ev_pos = jnp.broadcast_to(ev_pos, (bsz, n_ev, cfg.small_emb_dim))   # [B, E, 16]

            ev_val = jnp.clip(
                obs["opp_event_values"].astype(jnp.float32) / cfg.opp_event_value_scale,
                -5.0,
                5.0,
            )[..., None]                                                        # [B, E, 1]
            ev_in = jnp.concatenate(
                [
                    emb.log_type(ev_cats[..., 0]),
                    emb.card(ev_cats[..., 1]),
                    emb.card(ev_cats[..., 2]),
                    emb.area(ev_cats[..., 3]),
                    emb.area(ev_cats[..., 4]),
                    emb.attack(ev_cats[..., 5]),
                    ev_val,
                    ev_pos,
                ],
                axis=-1,
            )                                                                   # [B, E, 225]
            ev_tok = nn.silu(nn.Dense(cfg.zone_dim)(nn.LayerNorm()(ev_in)))     # [B, E, zone_dim]
            ev_pool = jnp.concatenate(
                [masked_mean(ev_tok, ev_mask), masked_last(ev_tok, ev_mask)],
                axis=-1,
            )                                                                   # [B, 2 * zone_dim]
            zone_vectors.append(nn.silu(nn.Dense(cfg.zone_dim)(nn.LayerNorm()(ev_pool))))

        # ------------------------------------------------------------------
        # 7. State Fusion Trunk -> h_state [B, d_model]
        # ------------------------------------------------------------------
        h_state = nn.Dense(cfg.d_model)(jnp.concatenate(zone_vectors, axis=-1))
        for i in range(cfg.trunk_layers):
            h_state = _ResidualMLPBlock(
                dim=cfg.d_model,
                dropout_rate=cfg.dropout_rate,
                name=f"trunk_block_{i}",
            )(h_state, deterministic=deterministic)
        h_state = nn.LayerNorm(name="state_norm")(h_state)                      # [B, d_model]

        # ------------------------------------------------------------------
        # 8. Legal Option Encoder -> e_opt [B, K, d_model]
        # ------------------------------------------------------------------
        opt_raw = emb.encode_option_raw(options["option_feats"])                # [B, K, 258]
        e_opt = nn.silu(nn.Dense(cfg.d_model)(nn.LayerNorm()(opt_raw)))
        e_opt = nn.Dense(cfg.d_model)(e_opt)                                    # [B, K, d_model]

        # ------------------------------------------------------------------
        # 9. Option Scorer -> raw_logits [B, K]
        # ------------------------------------------------------------------
        opt_mask = options["option_mask"]                                       # [B, K]
        if cfg.option_scorer == "dot":
            q = nn.Dense(cfg.d_model, name="dot_q")(h_state)[:, None, :]        # [B, 1, d_model]
            k = nn.Dense(cfg.d_model, name="dot_k")(e_opt)                      # [B, K, d_model]
            raw_logits = jnp.sum(q * k, axis=-1) / jnp.sqrt(float(cfg.d_model))
        else:
            if cfg.option_scorer == "attn_mlp":
                safe_opt_mask = make_safe_mask(opt_mask)                        # [B, K]
                attn_mask = nn.make_attention_mask(safe_opt_mask, safe_opt_mask)
                e_norm = nn.LayerNorm(name="opt_attn_norm")(e_opt)
                e_attn = nn.MultiHeadDotProductAttention(
                    num_heads=cfg.option_attn_heads,
                    dropout_rate=cfg.dropout_rate,
                    name="opt_self_attn",
                )(e_norm, e_norm, mask=attn_mask, deterministic=deterministic)
                e_opt = e_opt + e_attn
                e_ffn = nn.silu(nn.Dense(cfg.d_model * 2)(nn.LayerNorm(name="opt_ffn_norm")(e_opt)))
                e_ffn = nn.Dropout(rate=cfg.dropout_rate)(e_ffn, deterministic=deterministic)
                e_opt = e_opt + nn.Dense(cfg.d_model)(e_ffn)

            h_exp = jnp.broadcast_to(h_state[:, None, :], e_opt.shape)          # [B, K, d_model]
            pair = jnp.concatenate([e_opt, h_exp, e_opt * h_exp], axis=-1)      # [B, K, 3 * d_model]
            pair = nn.silu(nn.Dense(cfg.d_model)(nn.LayerNorm()(pair)))
            pair = nn.Dropout(rate=cfg.dropout_rate)(pair, deterministic=deterministic)
            raw_logits = nn.Dense(1, name="policy_head")(pair)[..., 0]          # [B, K]

        masked_logits = jnp.where(opt_mask, raw_logits, -1e9)                   # [B, K]

        # ------------------------------------------------------------------
        # 10. Auxiliary Value Head -> value_logit [B], win_prob [B]
        # ------------------------------------------------------------------
        v_h = nn.silu(nn.Dense(cfg.d_model // 2)(h_state))
        v_h = nn.Dropout(rate=cfg.dropout_rate)(v_h, deterministic=deterministic)
        value_logit = nn.Dense(1, name="value_head")(v_h)[..., 0]               # [B]

        return {
            "raw_logits": raw_logits,
            "logits": masked_logits,
            "value_logit": value_logit,
            "win_prob": jax.nn.sigmoid(value_logit),
        }
