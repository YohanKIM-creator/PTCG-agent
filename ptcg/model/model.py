"""PTCG-Former: Prompt-Conditioned Relational Entity Transformer & Autoregressive Pointer Policy.

Matches docs/assets/main_model_architecture.png and the three component deep-dives:
  1. Prompt-Conditioned Relational Entity Transformer Block (AdaLN-Single + RelBias + SwiGLU)
  2. Dual Entity-Pointer Binding + Option Self/Cross-Attention + Autoregressive Pointer Decoder
  3. Training-Only Privileged Branch (Asymmetric Critic V_priv w/ stop_grad + Aux Belief Head)
"""

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn

from ptcg.model.common import (
    OPT_DST_AREA_COL,
    OPT_DST_SLOT_COL,
    OPT_IS_SELF_COL,
    OPT_SRC_AREA_COL,
    OPT_SRC_SLOT_COL,
    OPT_TYPE_COL,
    PASS_NONE_OPTION_TYPE,
    AttentionPool,
    SharedVocabEmbeddings,
    SwiGLU,
    VocabConfig,
    make_safe_mask,
)

# AreaType IDs from ptcg/datasets/parser.py
_AREA_HAND = 2
_AREA_DISCARD = 3
_AREA_ACTIVE = 4
_AREA_BENCH = 5

# Entity Zone IDs for Pairwise Entity-Relation Attention Bias (7 zones)
_ZONE_CLS = 0
_ZONE_BOARD = 1
_ZONE_HAND = 2
_ZONE_DECK = 3
_ZONE_DISCARD = 4
_ZONE_KNOWN_HAND = 5
_ZONE_EVENTS = 6
_NUM_ZONES = 7

# Entity Owner IDs for Pairwise Entity-Relation Attention Bias (3 owners)
_OWNER_GLOBAL = 0
_OWNER_SELF = 1
_OWNER_OPP = 2
_NUM_OWNERS = 3


@dataclass(frozen=True, slots=True)
class PTCGFormerConfig:
    """Configuration for PTCGFormer, including ablation toggles matching the design doc."""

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

    card_emb_dim: int = 64
    attack_emb_dim: int = 32
    small_emb_dim: int = 16

    # Core Transformer & Option dimensions (~5.5M inference / ~6.8M train params)
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 8
    d_ff: int = 512                     # SwiGLU hidden dim (~5.5M inference params total)
    num_option_layers: int = 2
    d_ff_option: int = 512
    num_priv_layers: int = 2
    dropout_rate: float = 0.1

    # Tokenizer & Decoder limits
    max_opp_events_pos: int = 32
    max_opp_known_hand: int = 8
    opp_event_value_scale: float = 400.0
    max_action_len: int = 4
    belief_vocab_size: int = 2048
    shift_option_slots: bool = True

    # Ablation toggles (all True in full PTCG-Former)
    share_card_embedding: bool = True
    use_adaln_zero: bool = True
    use_rel_bias: bool = True
    use_dual_pointer: bool = True
    use_option_attn: bool = True
    use_ar_decoder: bool = True
    use_opp_known_hand: bool = True
    use_belief_head: bool = True
    use_priv_critic: bool = True
    stop_grad_obs_value: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.max_action_len < 1:
            raise ValueError(f"max_action_len must be >= 1, got {self.max_action_len}")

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


def resolve_option_entity_indices(
    option_feats: jax.Array,
    n_pkm_slots: int,
    max_hand: int,
    self_disc_idx: int,
    opp_disc_idx: int,
    shift_option_slots: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Map option (is_self, area, slot) coordinates into [0..N_ent-1] entity indices.

    Args:
        option_feats: Integer array of shape [B, K, 11].
        n_pkm_slots: Total board Pokémon slots (typically 18 = 2 * (1 + 8)).
        max_hand: Hand token capacity (typically 24).
        self_disc_idx: Entity index of self discard summary token.
        opp_disc_idx: Entity index of opponent discard summary token.
        shift_option_slots: Whether collate.py shifted src/dst slots by +1 (-1 -> 0).

    Returns:
        Tuple (src_idx, src_valid, dst_idx, dst_valid), each of shape [B, K].
    """
    half = n_pkm_slots // 2
    max_bench = half - 1
    board_start = 1
    hand_start = 1 + n_pkm_slots
    is_self = option_feats[..., OPT_IS_SELF_COL] == 1  # [B, K]
    slot_offset = 1 if shift_option_slots else 0

    def _map_side(area_col: int, slot_col: int) -> tuple[jax.Array, jax.Array]:
        area = option_feats[..., area_col]                      # [B, K]
        slot = option_feats[..., slot_col] - slot_offset        # [B, K]

        is_active = (area == _AREA_ACTIVE) & (slot == 0)
        is_bench = (area == _AREA_BENCH) & (slot >= 0) & (slot < max_bench)
        is_hand = (area == _AREA_HAND) & is_self & (slot >= 0) & (slot < max_hand)
        is_disc = area == _AREA_DISCARD

        active_idx = jnp.where(is_self, board_start, board_start + half)
        bench_idx = jnp.where(is_self, board_start + 1 + slot, board_start + half + 1 + slot)
        hand_idx = hand_start + slot
        disc_idx = jnp.where(is_self, self_disc_idx, opp_disc_idx)

        idx = jnp.zeros_like(area, dtype=jnp.int32)
        idx = jnp.where(is_active, active_idx, idx)
        idx = jnp.where(is_bench, bench_idx, idx)
        idx = jnp.where(is_hand, hand_idx, idx)
        idx = jnp.where(is_disc, disc_idx, idx)
        valid = is_active | is_bench | is_hand | is_disc
        return idx, valid

    src_idx, src_valid = _map_side(OPT_SRC_AREA_COL, OPT_SRC_SLOT_COL)
    dst_idx, dst_valid = _map_side(OPT_DST_AREA_COL, OPT_DST_SLOT_COL)
    return src_idx, src_valid, dst_idx, dst_valid


class _PromptConditioner(nn.Module):
    """Encodes current decision prompt into c_prompt [B, d_model] + shared AdaLN-Single base."""

    d_model: int
    use_adaln_zero: bool = True

    @nn.compact
    def __call__(
        self,
        obs: dict[str, jax.Array],
        emb: SharedVocabEmbeddings,
    ) -> tuple[jax.Array, jax.Array]:
        gc = obs["global_cats"]                                                 # [B, 5]
        prompt_in = jnp.concatenate(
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
        c = nn.silu(nn.Dense(self.d_model, name="prompt_fc1")(nn.RMSNorm()(prompt_in)))
        c_prompt = nn.Dense(self.d_model, name="prompt_fc2")(c)                 # [B, d_model]

        if self.use_adaln_zero:
            # PixArt-alpha AdaLN-Single: shared zero-init Linear(6 * d_model) across layers
            ada_base = nn.Dense(
                6 * self.d_model,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                name="adaln_base_proj",
            )(nn.silu(c_prompt))                                                # [B, 6 * d_model]
        else:
            ada_base = jnp.zeros((c_prompt.shape[0], 6 * self.d_model), dtype=c_prompt.dtype)

        return c_prompt, ada_base


class _TypedEntityTokenizer(nn.Module):
    """Converts raw observation zones into a typed entity sequence [B, N_ent, d_model]."""

    cfg: PTCGFormerConfig

    @nn.compact
    def __call__(
        self,
        obs: dict[str, jax.Array],
        c_prompt: jax.Array,
        emb: SharedVocabEmbeddings,
    ) -> dict[str, Any]:
        cfg = self.cfg
        d = cfg.d_model
        bsz = c_prompt.shape[0]
        zone_embed = nn.Embed(_NUM_ZONES, cfg.small_emb_dim, name="zone_embed")
        owner_embed = nn.Embed(_NUM_OWNERS, cfg.small_emb_dim, name="owner_embed")

        def _add_meta(tok: jax.Array, zone_id: int, owner_ids: jax.Array) -> jax.Array:
            # tok: [B, L, d], owner_ids: [B, L] or broadcastable [1, L]
            seq_len = tok.shape[1]
            z = zone_embed(jnp.full((bsz, seq_len), zone_id, dtype=jnp.int32))  # [B, L, 16]
            o = owner_embed(jnp.broadcast_to(owner_ids, (bsz, seq_len)))         # [B, L, 16]
            return tok + nn.Dense(d, use_bias=False, name=f"meta_proj_{zone_id}")(
                jnp.concatenate([z, o], axis=-1)
            )

        # 1. [CLS / PROMPT] token (1)
        cls_param = self.param("cls_token", nn.initializers.normal(0.02), (1, 1, d))
        cls_tok = jnp.broadcast_to(cls_param, (bsz, 1, d)) + c_prompt[:, None, :]
        cls_tok = _add_meta(cls_tok, _ZONE_CLS, jnp.zeros((1, 1), dtype=jnp.int32))
        cls_mask = jnp.ones((bsz, 1), dtype=bool)
        cls_zones = jnp.full((bsz, 1), _ZONE_CLS, dtype=jnp.int32)
        cls_owners = jnp.full((bsz, 1), _OWNER_GLOBAL, dtype=jnp.int32)
        cls_cids = jnp.zeros((bsz, 1), dtype=jnp.int32)

        # 2. Board Pokémon tokens (18)
        pkm_ids = obs["pkm_card_ids"]                                           # [B, 18]
        n_pkm = pkm_ids.shape[1]
        half = n_pkm // 2
        pkm_pos = nn.Embed(n_pkm, cfg.small_emb_dim, name="pkm_slot_pos")(
            jnp.arange(n_pkm, dtype=jnp.int32)
        )[None, :, :]
        pkm_in = jnp.concatenate(
            [
                emb.card(pkm_ids),
                emb.card(obs["pkm_tool_ids"]),
                obs["pkm_feats"].astype(jnp.float32),
                jnp.broadcast_to(pkm_pos, (bsz, n_pkm, cfg.small_emb_dim)),
            ],
            axis=-1,
        )                                                                       # [B, 18, 167]
        pkm_tok = nn.silu(nn.Dense(d, name="pkm_proj_1")(nn.RMSNorm()(pkm_in)))
        pkm_tok = nn.Dense(d, name="pkm_proj_2")(pkm_tok)                       # [B, 18, d]
        pkm_owner = jnp.concatenate(
            [
                jnp.full((1, half), _OWNER_SELF, dtype=jnp.int32),
                jnp.full((1, n_pkm - half), _OWNER_OPP, dtype=jnp.int32),
            ],
            axis=1,
        )                                                                       # [1, 18]
        pkm_tok = _add_meta(pkm_tok, _ZONE_BOARD, pkm_owner)
        pkm_mask = obs["pkm_mask"]                                              # [B, 18]
        pkm_zones = jnp.full((bsz, n_pkm), _ZONE_BOARD, dtype=jnp.int32)
        pkm_owners = jnp.broadcast_to(pkm_owner, (bsz, n_pkm))

        # 3. Hand card tokens (24)
        hand_ids = obs["hand_card_ids"]                                         # [B, 24]
        n_hand = hand_ids.shape[1]
        hand_tok = nn.Dense(d, name="hand_proj")(emb.card(hand_ids))            # [B, 24, d]
        hand_tok = _add_meta(hand_tok, _ZONE_HAND, jnp.full((1, n_hand), _OWNER_SELF, dtype=jnp.int32))
        hand_mask = obs["hand_mask"]                                            # [B, 24]
        hand_zones = jnp.full((bsz, n_hand), _ZONE_HAND, dtype=jnp.int32)
        hand_owners = jnp.full((bsz, n_hand), _OWNER_SELF, dtype=jnp.int32)

        # 4. Unseen deck tracker tokens (32)
        deck_ids = obs["deck_card_ids_seq"]                                     # [B, 32]
        n_deck = deck_ids.shape[1]
        deck_cnts = jnp.maximum(obs["deck_card_counts"].astype(jnp.float32), 0.0)[..., None]
        deck_in = jnp.concatenate([emb.card(deck_ids), deck_cnts], axis=-1)     # [B, 32, 65]
        deck_tok = nn.silu(nn.Dense(d, name="deck_proj")(deck_in))              # [B, 32, d]
        deck_tok = _add_meta(deck_tok, _ZONE_DECK, jnp.full((1, n_deck), _OWNER_SELF, dtype=jnp.int32))
        deck_mask = obs["deck_mask"]                                            # [B, 32]
        deck_zones = jnp.full((bsz, n_deck), _ZONE_DECK, dtype=jnp.int32)
        deck_owners = jnp.full((bsz, n_deck), _OWNER_SELF, dtype=jnp.int32)

        # 5. Attention-pooled Discard Summaries (2 tokens: self & opp)
        disc_card_proj = nn.Dense(d, name="disc_card_proj")
        disc_pool = AttentionPool(d_model=d, num_heads=4, name="disc_attn_pool")
        self_disc_seq = nn.silu(disc_card_proj(emb.card(obs["self_discard_ids"])))  # [B, 60, d]
        opp_disc_seq = nn.silu(disc_card_proj(emb.card(obs["opp_discard_ids"])))    # [B, 60, d]

        self_disc_tok = disc_pool(self_disc_seq, obs["self_discard_mask"])[:, None, :]  # [B, 1, d]
        opp_disc_tok = disc_pool(opp_disc_seq, obs["opp_discard_mask"])[:, None, :]     # [B, 1, d]
        disc_tok = jnp.concatenate([self_disc_tok, opp_disc_tok], axis=1)               # [B, 2, d]
        disc_owner = jnp.array([[_OWNER_SELF, _OWNER_OPP]], dtype=jnp.int32)
        disc_tok = _add_meta(disc_tok, _ZONE_DISCARD, disc_owner)
        disc_mask = jnp.stack(
            [
                jnp.any(obs["self_discard_mask"], axis=-1),
                jnp.any(obs["opp_discard_mask"], axis=-1),
            ],
            axis=1,
        )                                                                       # [B, 2]
        disc_zones = jnp.full((bsz, 2), _ZONE_DISCARD, dtype=jnp.int32)
        disc_owners = jnp.broadcast_to(disc_owner, (bsz, 2))
        disc_cids = jnp.zeros((bsz, 2), dtype=jnp.int32)

        self_disc_idx = 1 + n_pkm + n_hand + n_deck
        opp_disc_idx = self_disc_idx + 1

        tokens_list = [cls_tok, pkm_tok, hand_tok, deck_tok, disc_tok]
        masks_list = [cls_mask, pkm_mask, hand_mask, deck_mask, disc_mask]
        zones_list = [cls_zones, pkm_zones, hand_zones, deck_zones, disc_zones]
        owners_list = [cls_owners, pkm_owners, hand_owners, deck_owners, disc_owners]
        cids_list = [cls_cids, pkm_ids, hand_ids, deck_ids, disc_cids]

        # 6. Opp Known Hand tokens (8, optional — falls back cleanly to zero-masked tokens)
        if cfg.use_opp_known_hand:
            known_ids = obs.get(
                "opp_known_hand_ids",
                jnp.zeros((bsz, cfg.max_opp_known_hand), dtype=jnp.int32),
            )                                                                   # [B, K_kh]
            n_known = known_ids.shape[1]
            known_mask = obs.get(
                "opp_known_hand_mask",
                jnp.zeros((bsz, n_known), dtype=bool),
            )                                                                   # [B, K_kh]
            known_meta = obs.get(
                "opp_known_hand_meta",
                jnp.zeros((bsz, n_known, 2), dtype=jnp.float32),
            )                                                                   # [B, K_kh, 2]
            known_in = jnp.concatenate([emb.card(known_ids), known_meta.astype(jnp.float32)], axis=-1)
            known_tok = nn.silu(nn.Dense(d, name="known_hand_proj")(known_in))  # [B, 8, d]
            known_tok = _add_meta(
                known_tok,
                _ZONE_KNOWN_HAND,
                jnp.full((1, n_known), _OWNER_OPP, dtype=jnp.int32),
            )
            tokens_list.append(known_tok)
            masks_list.append(known_mask)
            zones_list.append(jnp.full((bsz, n_known), _ZONE_KNOWN_HAND, dtype=jnp.int32))
            owners_list.append(jnp.full((bsz, n_known), _OWNER_OPP, dtype=jnp.int32))
            cids_list.append(known_ids)

        # 7. Opponent Event History tokens (16 or 24)
        ev_cats = obs["opp_event_cats"]                                         # [B, E, 6]
        n_ev = ev_cats.shape[1]
        ev_pos = nn.Embed(cfg.max_opp_events_pos, cfg.small_emb_dim, name="opp_event_pos")(
            jnp.minimum(jnp.arange(n_ev, dtype=jnp.int32), cfg.max_opp_events_pos - 1)
        )[None, :, :]
        ev_val = jnp.clip(
            obs["opp_event_values"].astype(jnp.float32) / cfg.opp_event_value_scale,
            -5.0,
            5.0,
        )[..., None]                                                            # [B, E, 1]
        ev_in = jnp.concatenate(
            [
                emb.log_type(ev_cats[..., 0]),
                emb.card(ev_cats[..., 1]),
                emb.card(ev_cats[..., 2]),
                emb.area(ev_cats[..., 3]),
                emb.area(ev_cats[..., 4]),
                emb.attack(ev_cats[..., 5]),
                ev_val,
                jnp.broadcast_to(ev_pos, (bsz, n_ev, cfg.small_emb_dim)),
            ],
            axis=-1,
        )                                                                       # [B, E, 225]
        ev_tok = nn.silu(nn.Dense(d, name="opp_event_proj")(nn.RMSNorm()(ev_in)))
        ev_tok = _add_meta(ev_tok, _ZONE_EVENTS, jnp.full((1, n_ev), _OWNER_OPP, dtype=jnp.int32))

        tokens_list.append(ev_tok)
        masks_list.append(obs["opp_event_mask"])
        zones_list.append(jnp.full((bsz, n_ev), _ZONE_EVENTS, dtype=jnp.int32))
        owners_list.append(jnp.full((bsz, n_ev), _OWNER_OPP, dtype=jnp.int32))
        cids_list.append(ev_cats[..., 1])

        x_ent = jnp.concatenate(tokens_list, axis=1)                            # [B, N_ent, d]
        ent_mask = jnp.concatenate(masks_list, axis=1)                          # [B, N_ent]
        ent_zones = jnp.concatenate(zones_list, axis=1)                         # [B, N_ent]
        ent_owners = jnp.concatenate(owners_list, axis=1)                       # [B, N_ent]
        ent_cids = jnp.concatenate(cids_list, axis=1)                           # [B, N_ent]

        return {
            "x_ent": x_ent,
            "ent_mask": ent_mask,
            "ent_zones": ent_zones,
            "ent_owners": ent_owners,
            "ent_cids": ent_cids,
            "n_pkm": n_pkm,
            "n_hand": n_hand,
            "self_disc_idx": self_disc_idx,
            "opp_disc_idx": opp_disc_idx,
        }


class _PairwiseRelationBias(nn.Module):
    """Graphormer-style pairwise attention bias: B_zone + B_owner + B_same_card."""

    num_heads: int

    @nn.compact
    def __call__(
        self,
        zones: jax.Array,
        owners: jax.Array,
        card_ids: jax.Array,
    ) -> jax.Array:
        # zones, owners, card_ids: [B, N_ent] -> returns [B, H, N_ent, N_ent]
        zone_table = self.param(
            "zone_pair_bias",
            nn.initializers.zeros,
            (self.num_heads, _NUM_ZONES, _NUM_ZONES),
        )
        owner_table = self.param(
            "owner_pair_bias",
            nn.initializers.zeros,
            (self.num_heads, _NUM_OWNERS, _NUM_OWNERS),
        )
        same_card_weight = self.param(
            "same_card_bias",
            nn.initializers.zeros,
            (self.num_heads,),
        )

        # Pairwise lookup -> [B, N, N, H] -> transpose to [B, H, N, N]
        b_zone = jnp.transpose(
            zone_table[:, zones[:, :, None], zones[:, None, :]],
            (1, 0, 2, 3),
        )                                                                       # [B, H, N, N]
        b_owner = jnp.transpose(
            owner_table[:, owners[:, :, None], owners[:, None, :]],
            (1, 0, 2, 3),
        )                                                                       # [B, H, N, N]
        same_card = (card_ids[:, :, None] == card_ids[:, None, :]) & (card_ids[:, :, None] > 0)
        b_same = same_card[:, None, :, :].astype(jnp.float32) * same_card_weight[None, :, None, None]

        return b_zone + b_owner + b_same                                        # [B, H, N, N]


class _RelationalEntityTransformerBlock(nn.Module):
    """Prompt-Conditioned Relational Entity Transformer Block (AdaLN-Zero + Rel-MHSA + SwiGLU)."""

    d_model: int
    num_heads: int
    d_ff: int
    dropout_rate: float = 0.1
    use_adaln_zero: bool = True

    @nn.compact
    def __call__(
        self,
        x: jax.Array,
        ent_mask: jax.Array,
        ada_base: jax.Array,
        rel_bias: jax.Array | None = None,
        deterministic: bool = True,
    ) -> jax.Array:
        # x: [B, N, d], ent_mask: [B, N], ada_base: [B, 6*d], rel_bias: [B, H, N, N] | None
        bsz, seq_len, d = x.shape
        head_dim = d // self.num_heads

        if self.use_adaln_zero:
            layer_shift = self.param(
                "adaln_layer_shift",
                nn.initializers.zeros,
                (6, d),
            )
            ada = ada_base.reshape(bsz, 6, d) + layer_shift[None, :, :]         # [B, 6, d]
            gamma1, beta1, alpha1, gamma2, beta2, alpha2 = [ada[:, i : i + 1, :] for i in range(6)]
        else:
            zeros = jnp.zeros((bsz, 1, d), dtype=x.dtype)
            ones = jnp.ones((bsz, 1, d), dtype=x.dtype)
            gamma1, beta1, alpha1 = zeros, zeros, ones
            gamma2, beta2, alpha2 = zeros, zeros, ones

        # 1. Pre-Norm + AdaLN Modulation -> Relational Multi-Head Self-Attention
        h = nn.RMSNorm(name="norm1")(x)
        if self.use_adaln_zero:
            h = h * (1.0 + gamma1) + beta1

        qkv = nn.Dense(3 * d, use_bias=False, name="qkv_proj")(h)               # [B, N, 3*d]
        qkv = qkv.reshape(bsz, seq_len, 3, self.num_heads, head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]                     # [B, N, H, D_h]

        attn_logits = jnp.einsum("bnhd,bmhd->bhnm", q, k) / jnp.sqrt(float(head_dim))
        if rel_bias is not None:
            attn_logits = attn_logits + rel_bias                                # [B, H, N, N]

        safe_k_mask = make_safe_mask(ent_mask)[:, None, None, :]                # [B, 1, 1, N]
        attn_logits = jnp.where(safe_k_mask, attn_logits, -1e9)
        attn_probs = jax.nn.softmax(attn_logits, axis=-1)
        attn_probs = nn.Dropout(rate=self.dropout_rate)(attn_probs, deterministic=deterministic)

        attn_out = jnp.einsum("bhnm,bmhd->bnhd", attn_probs, v).reshape(bsz, seq_len, d)
        attn_out = nn.Dense(d, use_bias=False, name="out_proj")(attn_out)
        attn_out = nn.Dropout(rate=self.dropout_rate)(attn_out, deterministic=deterministic)
        x = x + alpha1 * attn_out                                               # [B, N, d]

        # 2. Pre-Norm + AdaLN Modulation -> SwiGLU FFN
        h2 = nn.RMSNorm(name="norm2")(x)
        if self.use_adaln_zero:
            h2 = h2 * (1.0 + gamma2) + beta2
        ffn_out = SwiGLU(
            d_model=d,
            d_ff=self.d_ff,
            dropout_rate=self.dropout_rate,
            name="swiglu",
        )(h2, deterministic=deterministic)
        x = x + alpha2 * ffn_out                                                # [B, N, d]
        return x


class _DualEntityPointerEncoder(nn.Module):
    """Binds raw legal options with gathered H_ent[src] & H_ent[dst] entity representations."""

    d_model: int
    use_dual_pointer: bool = True
    shift_option_slots: bool = True

    @nn.compact
    def __call__(
        self,
        options: dict[str, jax.Array],
        h_ent: jax.Array,
        n_pkm: int,
        n_hand: int,
        self_disc_idx: int,
        opp_disc_idx: int,
        emb: SharedVocabEmbeddings,
    ) -> jax.Array:
        opt_feats = options["option_feats"]                                     # [B, K, 11]
        bsz, k_opts, _ = opt_feats.shape
        e_raw = emb.encode_option_raw(opt_feats)                                # [B, K, 258]

        if self.use_dual_pointer:
            if "opt_src_ent_idx" in options and "opt_dst_ent_idx" in options:
                raw_src = options["opt_src_ent_idx"]
                raw_dst = options["opt_dst_ent_idx"]
                src_valid = raw_src >= 0
                dst_valid = raw_dst >= 0
                src_idx = jnp.clip(raw_src, 0, h_ent.shape[1] - 1)
                dst_idx = jnp.clip(raw_dst, 0, h_ent.shape[1] - 1)
            else:
                src_idx, src_valid, dst_idx, dst_valid = resolve_option_entity_indices(
                    opt_feats,
                    n_pkm_slots=n_pkm,
                    max_hand=n_hand,
                    self_disc_idx=self_disc_idx,
                    opp_disc_idx=opp_disc_idx,
                    shift_option_slots=self.shift_option_slots,
                )

            batch_idx = jnp.arange(bsz)[:, None]                                # [B, 1]
            h_src = jnp.where(src_valid[..., None], h_ent[batch_idx, src_idx], 0.0)
            h_dst = jnp.where(dst_valid[..., None], h_ent[batch_idx, dst_idx], 0.0)
            opt_in = jnp.concatenate([e_raw, h_src, h_dst, h_src * h_dst], axis=-1)
        else:
            opt_in = e_raw

        e_opt = nn.silu(nn.Dense(self.d_model, name="opt_fuse_1")(nn.RMSNorm()(opt_in)))
        e_opt = nn.Dense(self.d_model, name="opt_fuse_2")(e_opt)                # [B, K, d_model]
        return e_opt


class _OptionAttentionBlock(nn.Module):
    """Option Self-Attention + Option -> Entity Cross-Attention + SwiGLU FFN."""

    d_model: int
    num_heads: int
    d_ff: int
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(
        self,
        e_opt: jax.Array,
        opt_mask: jax.Array,
        h_ent: jax.Array,
        ent_mask: jax.Array,
        deterministic: bool = True,
    ) -> jax.Array:
        safe_opt = make_safe_mask(opt_mask)                                     # [B, K]
        safe_ent = make_safe_mask(ent_mask)                                     # [B, N_ent]

        # 1. Option Self-Attention (legal options compete)
        self_attn_mask = nn.make_attention_mask(safe_opt, safe_opt)             # [B, 1, K, K]
        h1 = nn.RMSNorm(name="opt_sa_norm")(e_opt)
        sa = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            name="opt_self_attn",
        )(h1, h1, mask=self_attn_mask, deterministic=deterministic)
        e_opt = e_opt + sa

        # 2. Option -> Entity Cross-Attention (Q = options, K/V = entities)
        cross_attn_mask = nn.make_attention_mask(safe_opt, safe_ent)            # [B, 1, K, N_ent]
        h2 = nn.RMSNorm(name="opt_ca_norm")(e_opt)
        ca = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            name="opt_cross_attn",
        )(h2, nn.RMSNorm(name="ent_kv_norm")(h_ent), mask=cross_attn_mask, deterministic=deterministic)
        e_opt = e_opt + ca

        # 3. SwiGLU FFN
        e_opt = e_opt + SwiGLU(
            d_model=self.d_model,
            d_ff=self.d_ff,
            dropout_rate=self.dropout_rate,
            name="opt_swiglu",
        )(nn.RMSNorm(name="opt_ffn_norm")(e_opt), deterministic=deterministic)
        return e_opt                                                            # [B, K, d]


class _AutoregressivePointerDecoder(nn.Module):
    """Sequential GRUCell pointer decoder over contextualized options E'_opt [B, K, d]."""

    d_model: int
    dropout_rate: float = 0.1
    max_action_len: int = 4

    def setup(self) -> None:
        d = self.d_model
        self.q0_proj = nn.Dense(d, name="q0_proj")
        self.stop_emb = self.param("stop_emb", nn.initializers.normal(0.02), (d,))
        self.gru = nn.GRUCell(features=d, name="query_gru")
        self.score_norm = nn.RMSNorm(name="score_norm")
        self.score_fc1 = nn.Dense(d, name="score_fc1")
        self.score_drop = nn.Dropout(rate=self.dropout_rate)
        self.score_fc2 = nn.Dense(1, name="score_fc2")

    def _init_query(self, h_cls: jax.Array, c_prompt: jax.Array) -> jax.Array:
        return jnp.tanh(self.q0_proj(jnp.concatenate([h_cls, c_prompt], axis=-1)))  # [B, d]

    def _extend_with_stop(self, e_opt: jax.Array) -> jax.Array:
        bsz = e_opt.shape[0]
        stop_tok = jnp.broadcast_to(self.stop_emb[None, None, :], (bsz, 1, self.d_model))
        return jnp.concatenate([e_opt, stop_tok], axis=1)                       # [B, K + 1, d]

    def _score_step(
        self,
        e_ext: jax.Array,
        q: jax.Array,
        opt_mask: jax.Array,
        used_mask: jax.Array,
        allow_stop: jax.Array,
        deterministic: bool,
    ) -> jax.Array:
        # e_ext: [B, K+1, d], q: [B, d] -> masked logits [B, K+1]
        q_exp = jnp.broadcast_to(q[:, None, :], e_ext.shape)                    # [B, K+1, d]
        pair = jnp.concatenate([e_ext, q_exp, e_ext * q_exp], axis=-1)          # [B, K+1, 3*d]
        h = nn.silu(self.score_fc1(self.score_norm(pair)))
        h = self.score_drop(h, deterministic=deterministic)
        raw = self.score_fc2(h)[..., 0]                                         # [B, K+1]

        valid_opts = opt_mask & (~used_mask)                                    # [B, K]
        ext_mask = jnp.concatenate([valid_opts, allow_stop[:, None]], axis=1)   # [B, K+1]
        return jnp.where(ext_mask, raw, -1e9)                                   # [B, K+1]

    def single_step_logits(
        self,
        e_opt: jax.Array,
        h_cls: jax.Array,
        c_prompt: jax.Array,
        opt_mask: jax.Array,
        deterministic: bool = True,
    ) -> jax.Array:
        """Compute step-0 raw option logits [B, K] (used for Plackett-Luce / compatibility)."""
        q0 = self._init_query(h_cls, c_prompt)
        if self.is_initializing():
            _ = self.gru(q0, e_opt[:, 0, :])
        e_ext = self._extend_with_stop(e_opt)
        bsz = e_opt.shape[0]
        k_opts = e_opt.shape[1]
        q_exp = jnp.broadcast_to(q0[:, None, :], (bsz, k_opts, self.d_model))
        pair = jnp.concatenate([e_opt, q_exp, e_opt * q_exp], axis=-1)
        h = nn.silu(self.score_fc1(self.score_norm(pair)))
        h = self.score_drop(h, deterministic=deterministic)
        raw_k = self.score_fc2(h)[..., 0]                                       # [B, K]
        # Touch stop_emb during init so parameters match teacher_force/decode
        _ = e_ext[:, -1, :]
        return raw_k

    def teacher_force(
        self,
        e_opt: jax.Array,
        h_cls: jax.Array,
        c_prompt: jax.Array,
        opt_mask: jax.Array,
        action_indices: jax.Array,
        action_lens: jax.Array,
        min_counts: jax.Array,
        max_counts: jax.Array,
        opt_feats: jax.Array | None = None,
        deterministic: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        """Teacher-forced unroll over ground-truth selections -> (ar_logits [B, A, K+1], raw_k [B, K])."""
        bsz, k_opts, _ = e_opt.shape
        n_steps = action_indices.shape[1]
        q = self._init_query(h_cls, c_prompt)                                   # [B, d]
        e_ext = self._extend_with_stop(e_opt)                                   # [B, K + 1, d]
        used_mask = jnp.zeros((bsz, k_opts), dtype=bool)
        is_pass_opt = (
            opt_feats[..., OPT_TYPE_COL] == PASS_NONE_OPTION_TYPE
            if opt_feats is not None
            else None
        )
        batch_idx = jnp.arange(bsz)

        # Also return unmasked step-0 raw logits over K options for compatibility/metrics
        q0_exp = jnp.broadcast_to(q[:, None, :], e_opt.shape)
        pair0 = jnp.concatenate([e_opt, q0_exp, e_opt * q0_exp], axis=-1)
        h0 = nn.silu(self.score_fc1(self.score_norm(pair0)))
        h0 = self.score_drop(h0, deterministic=deterministic)
        raw_step0 = self.score_fc2(h0)[..., 0]                                  # [B, K]

        step_logits: list[jax.Array] = []
        for t in range(n_steps):
            allow_stop = (t > 0) & (t >= min_counts) & (t < max_counts)
            # If a row has exhausted all valid options early, allow STOP to prevent all-masked NaN
            no_opts_left = ~jnp.any(opt_mask & (~used_mask), axis=-1)
            allow_stop = allow_stop | no_opts_left

            logits_t = self._score_step(e_ext, q, opt_mask, used_mask, allow_stop, deterministic)
            step_logits.append(logits_t)

            has_real_pick = (t < action_lens) & (action_indices[:, t] >= 0) & (action_indices[:, t] < k_opts)
            safe_pick = jnp.where(has_real_pick, jnp.clip(action_indices[:, t], 0, k_opts - 1), k_opts)

            picked_emb = e_ext[batch_idx, safe_pick]                            # [B, d]
            q_next, _ = self.gru(q, picked_emb)
            q = jnp.where(has_real_pick[:, None], q_next, q)

            picked_one_hot = jax.nn.one_hot(
                jnp.clip(action_indices[:, t], 0, k_opts - 1),
                k_opts,
                dtype=bool,
            )
            used_mask = used_mask | (picked_one_hot & has_real_pick[:, None])
            if t == 0 and is_pass_opt is not None:
                used_mask = used_mask | is_pass_opt

        ar_logits = jnp.stack(step_logits, axis=1)                              # [B, A, K + 1]
        return ar_logits, raw_step0

    def decode(
        self,
        e_opt: jax.Array,
        h_cls: jax.Array,
        c_prompt: jax.Array,
        opt_feats: jax.Array,
        opt_mask: jax.Array,
        min_counts: jax.Array,
        max_counts: jax.Array,
        rng: jax.Array | None = None,
        deterministic: bool = True,
    ) -> dict[str, jax.Array]:
        """Autoregressive greedy or categorical sampling over K options + STOP."""
        bsz, k_opts, _ = e_opt.shape
        q = self._init_query(h_cls, c_prompt)
        e_ext = self._extend_with_stop(e_opt)
        used_mask = jnp.zeros((bsz, k_opts), dtype=bool)
        is_pass_opt = opt_feats[..., OPT_TYPE_COL] == PASS_NONE_OPTION_TYPE
        stopped = ~jnp.any(opt_mask, axis=-1)
        batch_idx = jnp.arange(bsz)

        actions = jnp.full((bsz, self.max_action_len), -1, dtype=jnp.int32)
        action_mask = jnp.zeros((bsz, self.max_action_len), dtype=bool)
        joint_log_prob = jnp.zeros((bsz,), dtype=jnp.float32)
        joint_entropy = jnp.zeros((bsz,), dtype=jnp.float32)

        for t in range(self.max_action_len):
            active = (t < max_counts) & (~stopped)                              # [B]
            no_opts_left = ~jnp.any(opt_mask & (~used_mask), axis=-1)
            allow_stop = ((t > 0) & (t >= min_counts)) | no_opts_left

            logits_t = self._score_step(e_ext, q, opt_mask, used_mask, allow_stop, deterministic)
            safe_ext_mask = make_safe_mask(
                jnp.concatenate([opt_mask & (~used_mask), allow_stop[:, None]], axis=1)
            )
            safe_logits = jnp.where(safe_ext_mask, logits_t, -1e9)
            log_probs = jax.nn.log_softmax(safe_logits, axis=-1)
            probs = jax.nn.softmax(safe_logits, axis=-1)
            ent_t = -jnp.sum(jnp.where(safe_ext_mask, probs * log_probs, 0.0), axis=-1)

            if rng is None:
                a_t = jnp.argmax(safe_logits, axis=-1).astype(jnp.int32)
            else:
                rng, step_rng = jax.random.split(rng)
                a_t = jax.random.categorical(step_rng, safe_logits, axis=-1).astype(jnp.int32)

            lp_t = log_probs[batch_idx, a_t]
            joint_log_prob = joint_log_prob + jnp.where(active, lp_t, 0.0)
            joint_entropy = joint_entropy + jnp.where(active, ent_t, 0.0)

            chose_stop = a_t == k_opts
            safe_k_idx = jnp.minimum(a_t, k_opts - 1)
            chose_pass = (t == 0) & (opt_feats[batch_idx, safe_k_idx, OPT_TYPE_COL] == PASS_NONE_OPTION_TYPE)

            valid_pick = active & (~chose_stop)
            actions = actions.at[:, t].set(jnp.where(valid_pick, a_t, -1))
            action_mask = action_mask.at[:, t].set(valid_pick)

            picked_emb = e_ext[batch_idx, a_t]
            q_next, _ = self.gru(q, picked_emb)
            q = jnp.where(valid_pick[:, None], q_next, q)

            used_mask = used_mask | (jax.nn.one_hot(safe_k_idx, k_opts, dtype=bool) & valid_pick[:, None])
            if t == 0:
                used_mask = used_mask | is_pass_opt
            stopped = stopped | chose_stop | chose_pass | (~active)

        return {
            "actions": actions,
            "action_mask": action_mask,
            "joint_log_prob": joint_log_prob,
            "joint_entropy": joint_entropy,
        }


class _ObservationalValueHead(nn.Module):
    """Inference-legal value head reading [h_cls, AttnPool(H_ent)]."""

    d_model: int
    dropout_rate: float = 0.1
    stop_grad_value: bool = False

    @nn.compact
    def __call__(
        self,
        h_cls: jax.Array,
        h_ent: jax.Array,
        ent_mask: jax.Array,
        deterministic: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        h_pool = AttentionPool(d_model=self.d_model, num_heads=4, name="obs_val_pool")(
            h_ent, ent_mask
        )                                                                       # [B, d]
        v_in = jnp.concatenate([h_cls, h_pool], axis=-1)                        # [B, 2*d]
        if self.stop_grad_value:
            v_in = jax.lax.stop_gradient(v_in)
        h = nn.silu(nn.Dense(self.d_model // 2, name="val_fc1")(v_in))
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        value_logit = nn.Dense(1, name="val_fc2")(h)[..., 0]                    # [B]
        return value_logit, h_pool


class _OpponentBeliefHead(nn.Module):
    """Training-only auxiliary belief head predicting hidden opponent hand cards."""

    d_model: int
    belief_vocab_size: int
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(
        self,
        h_cls: jax.Array,
        h_pool: jax.Array,
        deterministic: bool = True,
    ) -> jax.Array:
        # Gradients intentionally flow back into h_cls & H_ent to teach deduction!
        h = nn.silu(nn.Dense(self.d_model, name="belief_fc1")(jnp.concatenate([h_cls, h_pool], axis=-1)))
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        prior_bias = -math.log(max(self.belief_vocab_size / 5.0, 2.0))
        return nn.Dense(
            self.belief_vocab_size,
            bias_init=nn.initializers.constant(prior_bias),
            name="belief_logits",
        )(h)                                                                    # [B, V_belief]


class _PrivilegedAsymmetricCritic(nn.Module):
    """Training-only Asymmetric Critic V_priv(s_full) over stopped-gradient H_ent."""

    d_model: int
    num_heads: int
    num_layers: int
    d_ff: int
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(
        self,
        privileged: dict[str, jax.Array],
        h_ent: jax.Array,
        ent_mask: jax.Array,
        h_cls: jax.Array,
        emb: SharedVocabEmbeddings,
        deterministic: bool = True,
    ) -> jax.Array:
        d = self.d_model
        # Stop gradients so PPO critic noise cannot distort Actor representations
        h_ent_sg = jax.lax.stop_gradient(h_ent)                                 # [B, N_ent, d]
        h_cls_sg = jax.lax.stop_gradient(h_cls)                                 # [B, d]
        safe_ent = make_safe_mask(ent_mask)

        priv_zone_emb = nn.Embed(3, 16, name="priv_zone_embed")
        bsz = h_cls.shape[0]

        def _tag(tok: jax.Array, zone_id: int) -> jax.Array:
            z = priv_zone_emb(jnp.full((bsz, tok.shape[1]), zone_id, dtype=jnp.int32))
            return tok + nn.Dense(d, use_bias=False, name=f"priv_z_{zone_id}")(z)

        # 1. Opponent True Hand [B, 24]
        opp_hand_tok = _tag(
            nn.Dense(d, name="priv_hand_proj")(jax.lax.stop_gradient(emb.card(privileged["opp_hand_ids"]))),
            0,
        )
        opp_hand_mask = privileged["opp_hand_mask"]

        # 2. Opponent Remaining Deck [B, 32]
        opp_deck_cnts = jnp.maximum(privileged["opp_deck_counts"].astype(jnp.float32), 0.0)[..., None]
        opp_deck_in = jnp.concatenate(
            [jax.lax.stop_gradient(emb.card(privileged["opp_deck_ids"])), opp_deck_cnts],
            axis=-1,
        )
        opp_deck_tok = _tag(nn.silu(nn.Dense(d, name="priv_deck_proj")(opp_deck_in)), 1)
        opp_deck_mask = privileged["opp_deck_mask"]

        # 3. Own Face-Down Prizes [B, 6] (optional)
        toks = [opp_hand_tok, opp_deck_tok]
        masks = [opp_hand_mask, opp_deck_mask]
        if "own_prize_ids" in privileged and "own_prize_mask" in privileged:
            prize_tok = _tag(
                nn.Dense(d, name="priv_prize_proj")(jax.lax.stop_gradient(emb.card(privileged["own_prize_ids"]))),
                2,
            )
            toks.append(prize_tok)
            masks.append(privileged["own_prize_mask"])

        p_tok = jnp.concatenate(toks, axis=1)                                   # [B, N_priv, d]
        p_mask = jnp.concatenate(masks, axis=1)                                 # [B, N_priv]
        safe_p = make_safe_mask(p_mask)

        for layer_idx in range(self.num_layers):
            sa_mask = nn.make_attention_mask(safe_p, safe_p)
            p_tok = p_tok + nn.MultiHeadDotProductAttention(
                num_heads=self.num_heads,
                dropout_rate=self.dropout_rate,
                name=f"priv_sa_{layer_idx}",
            )(
                nn.RMSNorm(name=f"priv_sa_norm_{layer_idx}")(p_tok),
                nn.RMSNorm(name=f"priv_sa_kv_{layer_idx}")(p_tok),
                mask=sa_mask,
                deterministic=deterministic,
            )

            ca_mask = nn.make_attention_mask(safe_p, safe_ent)
            p_tok = p_tok + nn.MultiHeadDotProductAttention(
                num_heads=self.num_heads,
                dropout_rate=self.dropout_rate,
                name=f"priv_ca_{layer_idx}",
            )(
                nn.RMSNorm(name=f"priv_ca_q_{layer_idx}")(p_tok),
                nn.RMSNorm(name=f"priv_ca_kv_{layer_idx}")(h_ent_sg),
                mask=ca_mask,
                deterministic=deterministic,
            )

            p_tok = p_tok + SwiGLU(
                d_model=d,
                d_ff=self.d_ff,
                dropout_rate=self.dropout_rate,
                name=f"priv_ffn_{layer_idx}",
            )(nn.RMSNorm(name=f"priv_ffn_norm_{layer_idx}")(p_tok), deterministic=deterministic)

        p_pool = AttentionPool(d_model=d, num_heads=4, name="priv_pool")(p_tok, p_mask)
        v_in = jnp.concatenate([h_cls_sg, p_pool], axis=-1)                     # [B, 2*d]
        v_h = nn.silu(nn.Dense(d // 2, name="priv_val_fc1")(v_in))
        v_h = nn.Dropout(rate=self.dropout_rate)(v_h, deterministic=deterministic)
        return nn.Dense(1, name="priv_val_fc2")(v_h)[..., 0]                    # [B]


class PTCGFormer(nn.Module):
    """Main PTCG-Former Policy-Value-Belief Architecture."""

    cfg: PTCGFormerConfig = PTCGFormerConfig()

    def setup(self) -> None:
        cfg = self.cfg
        self.shared_vocab = SharedVocabEmbeddings(
            vocab=cfg.to_vocab_config(),
            share_card_embedding=cfg.share_card_embedding,
            name="shared_vocab",
        )
        self.prompt_cond = _PromptConditioner(
            d_model=cfg.d_model,
            use_adaln_zero=cfg.use_adaln_zero,
            name="prompt_cond",
        )
        self.tokenizer = _TypedEntityTokenizer(cfg=cfg, name="entity_tokenizer")
        self.rel_bias = (
            _PairwiseRelationBias(num_heads=cfg.num_heads, name="rel_bias")
            if cfg.use_rel_bias
            else None
        )
        self.blocks = tuple(
            _RelationalEntityTransformerBlock(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                d_ff=cfg.d_ff,
                dropout_rate=cfg.dropout_rate,
                use_adaln_zero=cfg.use_adaln_zero,
                name=f"ent_block_{i}",
            )
            for i in range(cfg.num_layers)
        )
        self.final_norm = nn.RMSNorm(name="backbone_final_norm")

        self.opt_encoder = _DualEntityPointerEncoder(
            d_model=cfg.d_model,
            use_dual_pointer=cfg.use_dual_pointer,
            shift_option_slots=cfg.shift_option_slots,
            name="dual_pointer_opt_encoder",
        )
        self.opt_blocks = (
            tuple(
                _OptionAttentionBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    d_ff=cfg.d_ff_option,
                    dropout_rate=cfg.dropout_rate,
                    name=f"opt_block_{i}",
                )
                for i in range(cfg.num_option_layers)
            )
            if cfg.use_option_attn
            else ()
        )
        self.ar_decoder = _AutoregressivePointerDecoder(
            d_model=cfg.d_model,
            dropout_rate=cfg.dropout_rate,
            max_action_len=cfg.max_action_len,
            name="ar_decoder",
        )
        self.obs_value_head = _ObservationalValueHead(
            d_model=cfg.d_model,
            dropout_rate=cfg.dropout_rate,
            stop_grad_value=cfg.stop_grad_obs_value,
            name="obs_value_head",
        )
        self.belief_head = (
            _OpponentBeliefHead(
                d_model=cfg.d_model,
                belief_vocab_size=cfg.belief_vocab_size,
                dropout_rate=cfg.dropout_rate,
                name="belief_head",
            )
            if cfg.use_belief_head
            else None
        )
        self.priv_critic = (
            _PrivilegedAsymmetricCritic(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                num_layers=cfg.num_priv_layers,
                d_ff=cfg.d_ff,
                dropout_rate=cfg.dropout_rate,
                name="priv_critic",
            )
            if cfg.use_priv_critic
            else None
        )

    def _encode_state_and_options(
        self,
        obs: dict[str, jax.Array],
        options: dict[str, jax.Array],
        deterministic: bool,
    ) -> dict[str, Any]:
        c_prompt, ada_base = self.prompt_cond(obs, self.shared_vocab)
        tok_out = self.tokenizer(obs, c_prompt, self.shared_vocab)
        x_ent = tok_out["x_ent"]                                                # [B, N_ent, d]
        ent_mask = tok_out["ent_mask"]                                          # [B, N_ent]

        rel_b = (
            self.rel_bias(tok_out["ent_zones"], tok_out["ent_owners"], tok_out["ent_cids"])
            if self.rel_bias is not None
            else None
        )                                                                       # [B, H, N_ent, N_ent]

        for blk in self.blocks:
            x_ent = blk(x_ent, ent_mask, ada_base, rel_bias=rel_b, deterministic=deterministic)

        h_ent = self.final_norm(x_ent)                                          # [B, N_ent, d]
        h_cls = h_ent[:, 0, :]                                                  # [B, d]

        e_opt = self.opt_encoder(
            options=options,
            h_ent=h_ent,
            n_pkm=tok_out["n_pkm"],
            n_hand=tok_out["n_hand"],
            self_disc_idx=tok_out["self_disc_idx"],
            opp_disc_idx=tok_out["opp_disc_idx"],
            emb=self.shared_vocab,
        )                                                                       # [B, K, d]

        opt_mask = options["option_mask"]                                       # [B, K]
        for ob in self.opt_blocks:
            e_opt = ob(e_opt, opt_mask, h_ent, ent_mask, deterministic=deterministic)

        return {
            "c_prompt": c_prompt,
            "h_cls": h_cls,
            "h_ent": h_ent,
            "ent_mask": ent_mask,
            "e_opt": e_opt,
        }

    def __call__(
        self,
        obs: dict[str, jax.Array],
        options: dict[str, jax.Array],
        action_targets: dict[str, jax.Array] | None = None,
        privileged: dict[str, jax.Array] | None = None,
        deterministic: bool = True,
        run_training_heads: bool = False,
    ) -> dict[str, jax.Array]:
        enc = self._encode_state_and_options(obs, options, deterministic=deterministic)
        c_prompt = enc["c_prompt"]
        h_cls = enc["h_cls"]
        h_ent = enc["h_ent"]
        ent_mask = enc["ent_mask"]
        e_opt = enc["e_opt"]
        opt_mask = options["option_mask"]

        out: dict[str, jax.Array] = {}
        if self.cfg.use_ar_decoder and action_targets is not None:
            ar_logits, raw_logits = self.ar_decoder.teacher_force(
                e_opt=e_opt,
                h_cls=h_cls,
                c_prompt=c_prompt,
                opt_mask=opt_mask,
                action_indices=action_targets["action_indices"],
                action_lens=action_targets["action_lens"],
                min_counts=obs["min_counts"],
                max_counts=obs["max_counts"],
                opt_feats=options["option_feats"],
                deterministic=deterministic,
            )
            out["ar_logits"] = ar_logits                                        # [B, A, K + 1]
        else:
            raw_logits = self.ar_decoder.single_step_logits(
                e_opt=e_opt,
                h_cls=h_cls,
                c_prompt=c_prompt,
                opt_mask=opt_mask,
                deterministic=deterministic,
            )

        out["raw_logits"] = raw_logits                                          # [B, K]
        out["logits"] = jnp.where(opt_mask, raw_logits, -1e9)                   # [B, K]

        value_logit, h_pool = self.obs_value_head(
            h_cls, h_ent, ent_mask, deterministic=deterministic
        )
        out["value_logit"] = value_logit                                        # [B]
        out["win_prob"] = jax.nn.sigmoid(value_logit)                           # [B]

        if run_training_heads:
            if self.belief_head is not None:
                out["belief_card_logits"] = self.belief_head(
                    h_cls, h_pool, deterministic=deterministic
                )                                                               # [B, V_belief]
            if self.priv_critic is not None and privileged is not None:
                priv_logit = self.priv_critic(
                    privileged=privileged,
                    h_ent=h_ent,
                    ent_mask=ent_mask,
                    h_cls=h_cls,
                    emb=self.shared_vocab,
                    deterministic=deterministic,
                )
                out["priv_value_logit"] = priv_logit                            # [B]
                out["priv_win_prob"] = jax.nn.sigmoid(priv_logit)               # [B]

        return out

    def decode_actions(
        self,
        obs: dict[str, jax.Array],
        options: dict[str, jax.Array],
        rng: jax.Array | None = None,
        deterministic: bool = True,
    ) -> dict[str, jax.Array]:
        """Autoregressively decode legal actions and exact joint log-prob for inference / PPO."""
        enc = self._encode_state_and_options(obs, options, deterministic=deterministic)
        dec = self.ar_decoder.decode(
            e_opt=enc["e_opt"],
            h_cls=enc["h_cls"],
            c_prompt=enc["c_prompt"],
            opt_feats=options["option_feats"],
            opt_mask=options["option_mask"],
            min_counts=obs["min_counts"],
            max_counts=obs["max_counts"],
            rng=rng,
            deterministic=deterministic,
        )
        value_logit, _ = self.obs_value_head(
            enc["h_cls"], enc["h_ent"], enc["ent_mask"], deterministic=deterministic
        )
        return {
            **dec,
            "value_logit": value_logit,
            "win_prob": jax.nn.sigmoid(value_logit),
        }
