"""Shared JAX/Flax Linen building blocks, vocabularies, and NaN-safe masking helpers."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn

# Column indices inside options["option_feats"] ([B, K, 11]):
#   [opt_type, is_self, src_area, src_slot, src_card_id,
#    dst_area, dst_slot, dst_card_id, attack_id, energy_type, count_or_num]
OPT_TYPE_COL = 0
OPT_IS_SELF_COL = 1
OPT_SRC_AREA_COL = 2
OPT_SRC_SLOT_COL = 3
OPT_SRC_CARD_COL = 4
OPT_DST_AREA_COL = 5
OPT_DST_SLOT_COL = 6
OPT_DST_CARD_COL = 7
OPT_ATTACK_COL = 8
OPT_ENERGY_COL = 9
OPT_COUNT_NUM_COL = 10

PASS_NONE_OPTION_TYPE = 16


@dataclass(frozen=True, slots=True)
class VocabConfig:
    """Vocabulary sizes and embedding dimensions sized from 5-day PTCG replay analysis."""

    card_vocab_size: int = 2048         # observed 1..1430 (174 unique)
    attack_vocab_size: int = 2048       # observed 19..1751 (112 unique)
    select_type_vocab_size: int = 12    # observed 0..9
    select_context_vocab_size: int = 64 # observed 0..45
    option_type_vocab_size: int = 20    # observed 0..16 (incl. PASS_NONE=16)
    area_vocab_size: int = 16           # observed 0..14
    slot_vocab_size: int = 64           # shifted src/dst slot reaches 60 on deck search
    energy_type_vocab_size: int = 16    # observed 0..10
    log_type_vocab_size: int = 32       # observed log_type + 1 in 0..23

    card_emb_dim: int = 64
    attack_emb_dim: int = 32
    small_emb_dim: int = 16


def clip_ids(x: jax.Array, vocab_size: int) -> jax.Array:
    """Clamp categorical IDs into [0, vocab_size - 1] so OOB IDs never crash lookup."""
    return jnp.clip(x.astype(jnp.int32), 0, vocab_size - 1)


def make_safe_mask(mask: jax.Array) -> jax.Array:
    """Guarantee at least index 0 is True per row to avoid NaN in softmax/attention.

    Args:
        mask: Boolean mask of shape [B, L].

    Returns:
        Boolean mask of shape [B, L] where rows with all False have slot 0 set to True.
    """
    has_any = jnp.any(mask, axis=-1)
    return mask.at[:, 0].set(jnp.where(has_any, mask[:, 0], True))


def masked_mean(x: jax.Array, mask: jax.Array) -> jax.Array:
    """Compute masked mean over sequence axis 1: [B, L, D], [B, L] -> [B, D]."""
    m = mask[..., None].astype(x.dtype)          # [B, L, 1]
    denom = jnp.maximum(m.sum(axis=1), 1.0)      # [B, 1]
    return (x * m).sum(axis=1) / denom           # [B, D]


def masked_max(x: jax.Array, mask: jax.Array) -> jax.Array:
    """Compute masked max over sequence axis 1, returning 0.0 on all-False rows."""
    m = mask[..., None]                          # [B, L, 1]
    masked = jnp.where(m, x, -1e9)               # [B, L, D]
    mx = jnp.max(masked, axis=1)                 # [B, D]
    has_any = jnp.any(m, axis=1)                 # [B, 1]
    return jnp.where(has_any, mx, 0.0)           # [B, D]


def masked_last(x: jax.Array, mask: jax.Array) -> jax.Array:
    """Gather last valid token along axis 1: [B, L, D], [B, L] -> [B, D]."""
    lens = mask.astype(jnp.int32).sum(axis=1)    # [B]
    last_idx = jnp.maximum(lens - 1, 0)          # [B]
    gathered = jnp.take_along_axis(x, last_idx[:, None, None], axis=1)[:, 0, :]  # [B, D]
    return jnp.where(lens[:, None] > 0, gathered, 0.0)


class SharedVocabEmbeddings(nn.Module):
    """Shared categorical embedding bank used across observation zones and legal options."""

    vocab: VocabConfig = VocabConfig()
    share_card_embedding: bool = True

    def setup(self) -> None:
        v = self.vocab
        self.card_embed = nn.Embed(v.card_vocab_size, v.card_emb_dim, name="card_embed")
        self.opt_card_embed = (
            self.card_embed
            if self.share_card_embedding
            else nn.Embed(v.card_vocab_size, v.card_emb_dim, name="opt_card_embed")
        )
        self.attack_embed = nn.Embed(v.attack_vocab_size, v.attack_emb_dim, name="attack_embed")
        self.select_type_embed = nn.Embed(
            v.select_type_vocab_size, v.small_emb_dim, name="select_type_embed"
        )
        self.select_ctx_embed = nn.Embed(
            v.select_context_vocab_size, v.small_emb_dim, name="select_ctx_embed"
        )
        self.opt_type_embed = nn.Embed(
            v.option_type_vocab_size, v.small_emb_dim, name="opt_type_embed"
        )
        self.area_embed = nn.Embed(v.area_vocab_size, v.small_emb_dim, name="area_embed")
        self.slot_embed = nn.Embed(v.slot_vocab_size, v.small_emb_dim, name="slot_embed")
        self.energy_embed = nn.Embed(
            v.energy_type_vocab_size, v.small_emb_dim, name="energy_embed"
        )
        self.log_type_embed = nn.Embed(
            v.log_type_vocab_size, v.small_emb_dim, name="log_type_embed"
        )

    def card(self, ids: jax.Array) -> jax.Array:
        return self.card_embed(clip_ids(ids, self.vocab.card_vocab_size))

    def opt_card(self, ids: jax.Array) -> jax.Array:
        return self.opt_card_embed(clip_ids(ids, self.vocab.card_vocab_size))

    def attack(self, ids: jax.Array) -> jax.Array:
        return self.attack_embed(clip_ids(ids, self.vocab.attack_vocab_size))

    def select_type(self, ids: jax.Array) -> jax.Array:
        return self.select_type_embed(clip_ids(ids, self.vocab.select_type_vocab_size))

    def select_ctx(self, ids: jax.Array) -> jax.Array:
        return self.select_ctx_embed(clip_ids(ids, self.vocab.select_context_vocab_size))

    def log_type(self, ids: jax.Array) -> jax.Array:
        return self.log_type_embed(clip_ids(ids, self.vocab.log_type_vocab_size))

    def area(self, ids: jax.Array) -> jax.Array:
        return self.area_embed(clip_ids(ids, self.vocab.area_vocab_size))

    def encode_option_raw(self, option_feats: jax.Array) -> jax.Array:
        """Embed raw option feature table: [B, K, 11] -> [B, K, D_opt_raw]."""
        v = self.vocab
        count_num = jnp.log1p(
            jnp.maximum(option_feats[..., OPT_COUNT_NUM_COL].astype(jnp.float32), 0.0)
        )[..., None]  # [B, K, 1]
        is_self = option_feats[..., OPT_IS_SELF_COL : OPT_IS_SELF_COL + 1].astype(jnp.float32)

        return jnp.concatenate(
            [
                self.opt_type_embed(clip_ids(option_feats[..., OPT_TYPE_COL], v.option_type_vocab_size)),
                is_self,
                self.area(option_feats[..., OPT_SRC_AREA_COL]),
                self.slot_embed(clip_ids(option_feats[..., OPT_SRC_SLOT_COL], v.slot_vocab_size)),
                self.opt_card(option_feats[..., OPT_SRC_CARD_COL]),
                self.area(option_feats[..., OPT_DST_AREA_COL]),
                self.slot_embed(clip_ids(option_feats[..., OPT_DST_SLOT_COL], v.slot_vocab_size)),
                self.opt_card(option_feats[..., OPT_DST_CARD_COL]),
                self.attack(option_feats[..., OPT_ATTACK_COL]),
                self.energy_embed(clip_ids(option_feats[..., OPT_ENERGY_COL], v.energy_type_vocab_size)),
                count_num,
            ],
            axis=-1,
        )  # [B, K, 6*small + 2*card + attack + 2 = 258]


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    d_model: int
    d_ff: int
    dropout_rate: float = 0.0

    @nn.compact
    def __call__(self, x: jax.Array, deterministic: bool = True) -> jax.Array:
        # x: [..., d_model]
        gate = nn.silu(nn.Dense(self.d_ff, use_bias=False, name="w_gate")(x))
        up = nn.Dense(self.d_ff, use_bias=False, name="w_up")(x)
        h = gate * up                                                           # [..., d_ff]
        h = nn.Dropout(rate=self.dropout_rate)(h, deterministic=deterministic)
        return nn.Dense(self.d_model, use_bias=False, name="w_down")(h)         # [..., d_model]


class AttentionPool(nn.Module):
    """Single-query cross-attention pooling over variable-length sets: [B, L, D] -> [B, D]."""

    d_model: int
    num_heads: int = 4

    @nn.compact
    def __call__(self, x: jax.Array, mask: jax.Array) -> jax.Array:
        # x: [B, L, D], mask: [B, L]
        bsz = x.shape[0]
        query = self.param(
            "pool_query",
            nn.initializers.normal(stddev=0.02),
            (1, 1, self.d_model),
        )
        q = jnp.broadcast_to(query, (bsz, 1, self.d_model))                     # [B, 1, D]
        safe_mask = make_safe_mask(mask)                                        # [B, L]
        attn_mask = nn.make_attention_mask(
            jnp.ones((bsz, 1), dtype=bool),
            safe_mask,
        )                                                                       # [B, 1, 1, L]

        pooled = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.d_model,
            out_features=self.d_model,
            name="pool_attn",
        )(nn.RMSNorm()(q), nn.RMSNorm()(x), mask=attn_mask)[:, 0, :]            # [B, D]

        has_any = jnp.any(mask, axis=-1, keepdims=True)                         # [B, 1]
        return jnp.where(has_any, pooled, 0.0)                                  # [B, D]


def count_parameters(params: Any) -> int:
    """Return total number of scalar parameters in a Flax parameter PyTree."""
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
