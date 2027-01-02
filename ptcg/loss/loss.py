"""Pure-JAX loss functions and exact metric aggregation for Baseline & PTCG-Former."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import optax

from ptcg.model.common import OPT_TYPE_COL, PASS_NONE_OPTION_TYPE, make_safe_mask


@dataclass(frozen=True, slots=True)
class BCLossConfig:
    """Loss configuration for Behavioral Cloning, auxiliary heads, and AR multi-select."""

    policy_loss_type: str = "soft_ce"    # "soft_ce" | "bce" | "ar_ce"
    label_smoothing: float = 0.0
    value_label_smoothing: float = 0.0
    value_loss_type: str = "bce"         # "bce" | "mse"
    value_loss_weight: float = 0.5
    priv_value_loss_weight: float = 0.5
    belief_loss_weight: float = 0.2
    belief_loss_mode: str = "per_card"   # "per_card" | "sum" | "mean"
    entropy_coef: float = 0.0
    choice_only_policy_loss: bool = False

    def __post_init__(self) -> None:
        if self.policy_loss_type not in ("soft_ce", "bce", "ar_ce"):
            raise ValueError(
                f"policy_loss_type must be 'soft_ce', 'bce', or 'ar_ce', got {self.policy_loss_type!r}"
            )
        if self.value_loss_type not in ("bce", "mse"):
            raise ValueError(
                f"value_loss_type must be 'bce' or 'mse', got {self.value_loss_type!r}"
            )
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError(
                f"label_smoothing must be in [0, 1), got {self.label_smoothing}"
            )
        if not (0.0 <= self.value_label_smoothing < 1.0):
            raise ValueError(
                f"value_label_smoothing must be in [0, 1), got {self.value_label_smoothing}"
            )
        if self.belief_loss_mode not in ("per_card", "sum", "mean"):
            raise ValueError(
                f"belief_loss_mode must be 'per_card', 'sum', or 'mean', got {self.belief_loss_mode!r}"
            )


def _compute_ar_policy_loss(
    ar_logits: jax.Array,
    obs: dict[str, jax.Array],
    options: dict[str, jax.Array],
    targets: dict[str, jax.Array],
) -> jax.Array:
    """Compute exact teacher-forced autoregressive cross-entropy over [B, A, K + 1]."""
    bsz, n_steps, ext_k = ar_logits.shape
    k_opts = ext_k - 1
    action_indices = targets["action_indices"].astype(jnp.int32)         # [B, A]
    action_lens = targets["action_lens"].astype(jnp.int32)               # [B]
    max_counts = obs["max_counts"].astype(jnp.int32)                     # [B]
    opt_feats = options["option_feats"]                                  # [B, K, 11]

    t_idx = jnp.arange(n_steps, dtype=jnp.int32)[None, :]                # [1, A]
    has_pick = (t_idx < action_lens[:, None]) & (action_indices >= 0) & (action_indices < k_opts)

    first_idx = jnp.clip(action_indices[:, 0], 0, k_opts - 1)
    first_opt_type = opt_feats[jnp.arange(bsz), first_idx, OPT_TYPE_COL]
    is_pass_first = (action_lens == 1) & (first_opt_type == PASS_NONE_OPTION_TYPE)

    is_stop_step = (
        (t_idx == action_lens[:, None])
        & (t_idx > 0)
        & (action_lens[:, None] < max_counts[:, None])
        & (~is_pass_first[:, None])
    )
    step_active = (has_pick | is_stop_step).astype(jnp.float32)          # [B, A]
    step_target = jnp.where(has_pick, jnp.clip(action_indices, 0, k_opts - 1), k_opts)

    # Guard against all -1e9 rows on inactive padded tail batches
    valid_mask = ar_logits > -1e8                                        # [B, A, K + 1]
    has_any = jnp.any(valid_mask, axis=-1, keepdims=True)                # [B, A, 1]
    safe_logits = jnp.where(has_any, ar_logits, 0.0)                     # [B, A, K + 1]
    log_probs = jax.nn.log_softmax(safe_logits, axis=-1)                 # [B, A, K + 1]

    target_lp = jnp.take_along_axis(log_probs, step_target[..., None], axis=-1)[..., 0]
    return -jnp.sum(target_lp * step_active, axis=-1)                    # [B]


def compute_bc_loss_and_metrics(
    outputs: dict[str, jax.Array],
    batch: dict[str, Any],
    cfg: BCLossConfig,
    privileged_targets: dict[str, jax.Array] | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute NaN-safe BC + auxiliary losses and exact numerator/denominator metric sums."""
    obs = batch["obs"]
    options = batch["options"]
    targets = batch["targets"]

    batch_mask = batch["batch_mask"].astype(bool)                        # [B]
    opt_mask = options["option_mask"].astype(bool)                       # [B, K]
    has_any_opt = jnp.any(opt_mask, axis=-1)                             # [B]
    # Guarantee slot 0 is unmasked on padded tail rows so softmax/log_softmax never emit NaN
    safe_opt_mask = make_safe_mask(opt_mask)                             # [B, K]

    raw_logits = outputs["raw_logits"]                                   # [B, K]
    safe_logits = jnp.where(safe_opt_mask, raw_logits, -1e9)             # [B, K]
    log_probs = jax.nn.log_softmax(safe_logits, axis=-1)                 # [B, K]
    probs = jax.nn.softmax(safe_logits, axis=-1)                         # [B, K]

    # 1. Policy loss
    if cfg.policy_loss_type == "ar_ce" and "ar_logits" in outputs:
        per_step_pi = _compute_ar_policy_loss(outputs["ar_logits"], obs, options, targets)
    elif cfg.policy_loss_type == "bce":
        bce_mat = optax.sigmoid_binary_cross_entropy(
            raw_logits, targets["action_multi_hot"].astype(jnp.float32)
        )
        n_valid = jnp.maximum(opt_mask.sum(axis=-1).astype(jnp.float32), 1.0)
        per_step_pi = jnp.sum(jnp.where(opt_mask, bce_mat, 0.0), axis=-1) / n_valid
    else:
        target_probs = targets["action_probs"].astype(jnp.float32)       # [B, K]
        if cfg.label_smoothing > 0.0:
            n_valid = jnp.maximum(opt_mask.sum(axis=-1, keepdims=True).astype(jnp.float32), 1.0)
            uniform = opt_mask.astype(jnp.float32) / n_valid
            target_probs = (1.0 - cfg.label_smoothing) * target_probs + cfg.label_smoothing * uniform
        per_step_pi = -jnp.sum(jnp.where(safe_opt_mask, target_probs * log_probs, 0.0), axis=-1)

    per_step_ent = -jnp.sum(jnp.where(safe_opt_mask, probs * log_probs, 0.0), axis=-1)

    # 2. Observational Value loss
    value_logit = outputs["value_logit"]                                 # [B]
    win_targets = targets["win_targets"].astype(jnp.float32)             # [B]
    round_rewards = targets["round_rewards"].astype(jnp.float32)         # [B]
    eps_v = cfg.value_label_smoothing
    smooth_win_targets = win_targets * (1.0 - eps_v) + 0.5 * eps_v
    smooth_round_rewards = round_rewards * (1.0 - eps_v)
    if cfg.value_loss_type == "bce":
        per_step_val = optax.sigmoid_binary_cross_entropy(value_logit, smooth_win_targets)
    else:
        per_step_val = ((2.0 * jax.nn.sigmoid(value_logit) - 1.0) - smooth_round_rewards) ** 2

    batch_w = batch_mask.astype(jnp.float32)                             # [B]
    has_choice = targets["has_choice_mask"].astype(bool)                 # [B]
    choice_mask = batch_mask & has_choice                                # [B]
    pi_w = (choice_mask if cfg.choice_only_policy_loss else (batch_mask & has_any_opt)).astype(
        jnp.float32
    )

    pi_w_sum = jnp.maximum(pi_w.sum(), 1.0)
    val_w_sum = jnp.maximum(batch_w.sum(), 1.0)

    policy_loss_sum = jnp.sum(per_step_pi * pi_w)
    entropy_sum = jnp.sum(per_step_ent * pi_w)
    value_loss_sum = jnp.sum(per_step_val * batch_w)

    policy_loss = policy_loss_sum / pi_w_sum
    entropy = entropy_sum / pi_w_sum
    value_loss = value_loss_sum / val_w_sum

    total_loss = policy_loss + cfg.value_loss_weight * value_loss - cfg.entropy_coef * entropy

    # 3. Optional Training-Only Privileged Critic & Belief losses
    priv_val_loss_sum = jnp.asarray(0.0, dtype=jnp.float32)
    if "priv_value_logit" in outputs and cfg.priv_value_loss_weight > 0.0:
        priv_logit = outputs["priv_value_logit"]
        if cfg.value_loss_type == "bce":
            per_step_priv = optax.sigmoid_binary_cross_entropy(priv_logit, smooth_win_targets)
        else:
            per_step_priv = ((2.0 * jax.nn.sigmoid(priv_logit) - 1.0) - smooth_round_rewards) ** 2
        priv_val_loss_sum = jnp.sum(per_step_priv * batch_w)
        total_loss = total_loss + cfg.priv_value_loss_weight * (priv_val_loss_sum / val_w_sum)

    belief_loss_sum = jnp.asarray(0.0, dtype=jnp.float32)
    belief_weight_sum = jnp.asarray(0.0, dtype=jnp.float32)
    if (
        "belief_card_logits" in outputs
        and privileged_targets is not None
        and "opp_hand_multi_hot" in privileged_targets
        and cfg.belief_loss_weight > 0.0
    ):
        opp_hand_mh = privileged_targets["opp_hand_multi_hot"].astype(jnp.float32)
        priv_valid = batch_mask & (
            jnp.any(opp_hand_mh > 0.5, axis=-1) | (obs["global_scalars"][:, 13] <= 1e-4)
        )
        priv_w = priv_valid.astype(jnp.float32)
        priv_w_sum = jnp.maximum(priv_w.sum(), 1.0)
        belief_bce = optax.sigmoid_binary_cross_entropy(
            outputs["belief_card_logits"],
            opp_hand_mh,
        )
        if cfg.belief_loss_mode == "sum":
            per_step_belief = jnp.sum(belief_bce, axis=-1)               # [B]
        elif cfg.belief_loss_mode == "per_card":
            n_hand_cards = jnp.maximum(jnp.sum(opp_hand_mh, axis=-1), 1.0)
            per_step_belief = jnp.sum(belief_bce, axis=-1) / n_hand_cards  # [B]
        else:
            per_step_belief = jnp.mean(belief_bce, axis=-1)              # [B]
        belief_loss_sum = jnp.sum(per_step_belief * priv_w)
        belief_weight_sum = priv_w.sum()
        total_loss = total_loss + cfg.belief_loss_weight * (belief_loss_sum / priv_w_sum)

    # 4. Exact numerator/denominator evaluation metrics
    choice_f = choice_mask.astype(jnp.float32)
    action_multi_hot = targets["action_multi_hot"] > 0.5                 # [B, K]
    action_lens = targets["action_lens"].astype(jnp.int32)               # [B]

    pred_top1 = jnp.argmax(safe_logits, axis=-1)                         # [B]
    top1_hit = jnp.take_along_axis(action_multi_hot, pred_top1[:, None], axis=-1)[:, 0]

    order = jnp.argsort(-safe_logits, axis=-1)
    ranks = jnp.argsort(order, axis=-1)
    top3_hit = jnp.any(((ranks < 3) & safe_opt_mask) & action_multi_hot, axis=-1)

    topk_mask = (ranks < jnp.maximum(action_lens, 1)[:, None]) & opt_mask
    exact_set_hit = jnp.all((topk_mask == action_multi_hot) | (~opt_mask), axis=-1)

    single_mask = (choice_mask & (action_lens == 1)).astype(jnp.float32)
    multi_mask = (choice_mask & (action_lens > 1)).astype(jnp.float32)

    select_type = obs["global_cats"][:, 0]
    main_mask = (choice_mask & (select_type == 0)).astype(jnp.float32)
    card_mask = (choice_mask & (select_type == 1)).astype(jnp.float32)
    other_mask = (choice_mask & (select_type != 0) & (select_type != 1)).astype(jnp.float32)

    win_prob = outputs["win_prob"]
    non_draw = (batch_mask & (jnp.abs(round_rewards) > 0.5)).astype(jnp.float32)
    value_brier = (win_prob - win_targets) ** 2
    value_acc = ((win_prob >= 0.5) == (win_targets >= 0.5)).astype(jnp.float32)

    metrics = {
        "policy_loss_sum": policy_loss_sum,
        "policy_weight_sum": pi_w.sum(),
        "value_loss_sum": value_loss_sum,
        "priv_value_loss_sum": priv_val_loss_sum,
        "belief_loss_sum": belief_loss_sum,
        "belief_weight_sum": belief_weight_sum,
        "value_weight_sum": batch_w.sum(),
        "entropy_sum": entropy_sum,
        "total_loss_sum": total_loss * batch_w.sum(),
        "top1_hits": jnp.sum(top1_hit.astype(jnp.float32) * choice_f),
        "top3_hits": jnp.sum(top3_hit.astype(jnp.float32) * choice_f),
        "exact_set_hits": jnp.sum(exact_set_hit.astype(jnp.float32) * choice_f),
        "choice_count": choice_f.sum(),
        "single_select_hits": jnp.sum(top1_hit.astype(jnp.float32) * single_mask),
        "single_select_count": single_mask.sum(),
        "multi_select_exact_hits": jnp.sum(exact_set_hit.astype(jnp.float32) * multi_mask),
        "multi_select_count": multi_mask.sum(),
        "main_top1_hits": jnp.sum(top1_hit.astype(jnp.float32) * main_mask),
        "main_count": main_mask.sum(),
        "card_top1_hits": jnp.sum(top1_hit.astype(jnp.float32) * card_mask),
        "card_count": card_mask.sum(),
        "other_top1_hits": jnp.sum(top1_hit.astype(jnp.float32) * other_mask),
        "other_count": other_mask.sum(),
        "value_brier_sum": jnp.sum(value_brier * batch_w),
        "value_acc_hits": jnp.sum(value_acc * non_draw),
        "value_non_draw_count": non_draw.sum(),
    }
    return total_loss, metrics


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0.0 else 0.0


def aggregate_metric_sums(sums: dict[str, float]) -> dict[str, float]:
    """Convert accumulated numerator/denominator sums into exact epoch rates."""
    pi_w = sums.get("policy_weight_sum", 0.0)
    val_w = sums.get("value_weight_sum", 0.0)
    choice_n = sums.get("choice_count", 0.0)
    non_draw_n = sums.get("value_non_draw_count", 0.0)

    return {
        "total_loss": _safe_div(sums.get("total_loss_sum", 0.0), val_w),
        "policy_loss": _safe_div(sums.get("policy_loss_sum", 0.0), pi_w),
        "value_loss": _safe_div(sums.get("value_loss_sum", 0.0), val_w),
        "priv_value_loss": _safe_div(sums.get("priv_value_loss_sum", 0.0), val_w),
        "belief_loss": _safe_div(
            sums.get("belief_loss_sum", 0.0), sums.get("belief_weight_sum", val_w)
        ),
        "entropy": _safe_div(sums.get("entropy_sum", 0.0), pi_w),
        "top1_acc": _safe_div(sums.get("top1_hits", 0.0), choice_n),
        "top3_acc": _safe_div(sums.get("top3_hits", 0.0), choice_n),
        "exact_set_acc": _safe_div(sums.get("exact_set_hits", 0.0), choice_n),
        "single_select_acc": _safe_div(
            sums.get("single_select_hits", 0.0), sums.get("single_select_count", 0.0)
        ),
        "multi_select_exact_acc": _safe_div(
            sums.get("multi_select_exact_hits", 0.0), sums.get("multi_select_count", 0.0)
        ),
        "main_top1_acc": _safe_div(
            sums.get("main_top1_hits", 0.0), sums.get("main_count", 0.0)
        ),
        "card_top1_acc": _safe_div(
            sums.get("card_top1_hits", 0.0), sums.get("card_count", 0.0)
        ),
        "other_top1_acc": _safe_div(
            sums.get("other_top1_hits", 0.0), sums.get("other_count", 0.0)
        ),
        "value_brier": _safe_div(sums.get("value_brier_sum", 0.0), val_w),
        "value_acc": _safe_div(sums.get("value_acc_hits", 0.0), non_draw_n),
        "n_steps": float(val_w),
        "n_choice_steps": float(choice_n),
    }
