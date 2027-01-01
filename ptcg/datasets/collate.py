"""Pure-NumPy batch collation producing static-shape JAX PyTrees for BC and online inference."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from ptcg.datasets.parser import NUM_OPT_CATS, EncodedStep

OBS_FLOAT_FIELDS: tuple[str, ...] = (
    "global_scalars",
    "pkm_feats",
    "deck_card_counts",
)

OBS_INT_FIELDS: tuple[str, ...] = (
    "global_cats",
    "pkm_card_ids",
    "pkm_tool_ids",
    "hand_card_ids",
    "self_discard_ids",
    "opp_discard_ids",
    "deck_card_ids_seq",
    "min_counts",
    "max_counts",
)

OPT_SRC_SLOT_COL = 3
OPT_DST_SLOT_COL = 6


def _make_len_mask(lens: np.ndarray, max_len: int) -> np.ndarray:
    return np.arange(max_len, dtype=np.int32)[None, :] < lens[:, None]


def _pad_tree_axis0(tree: Any, pad_size: int) -> Any:
    if isinstance(tree, dict):
        return {k: _pad_tree_axis0(v, pad_size) for k, v in tree.items()}
    if isinstance(tree, np.ndarray):
        pad_width = [(0, pad_size)] + [(0, 0)] * (tree.ndim - 1)
        return np.pad(tree, pad_width, mode="constant", constant_values=0)
    return tree


def _collate_obs(obs_list: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key in OBS_FLOAT_FIELDS:
        out[key] = np.stack([o[key] for o in obs_list], axis=0).astype(np.float32)
    for key in OBS_INT_FIELDS:
        out[key] = np.stack([o[key] for o in obs_list], axis=0).astype(np.int32)

    opp_events = np.stack([o["opp_events"] for o in obs_list], axis=0).astype(np.int32)
    out["opp_event_cats"] = opp_events[..., :6]
    out["opp_event_values"] = opp_events[..., 6].astype(np.float32)

    hand_lens = np.asarray([o["hand_lens"] for o in obs_list], dtype=np.int32)
    self_discard_lens = np.asarray(
        [o["self_discard_lens"] for o in obs_list], dtype=np.int32
    )
    opp_discard_lens = np.asarray(
        [o["opp_discard_lens"] for o in obs_list], dtype=np.int32
    )
    opp_event_lens = np.asarray([o["opp_event_lens"] for o in obs_list], dtype=np.int32)

    out["pkm_mask"] = out["pkm_card_ids"] > 0
    out["hand_mask"] = _make_len_mask(hand_lens, out["hand_card_ids"].shape[1])
    out["self_discard_mask"] = _make_len_mask(
        self_discard_lens, out["self_discard_ids"].shape[1]
    )
    out["opp_discard_mask"] = _make_len_mask(
        opp_discard_lens, out["opp_discard_ids"].shape[1]
    )
    out["opp_event_mask"] = _make_len_mask(opp_event_lens, opp_events.shape[1])
    out["deck_mask"] = out["deck_card_ids_seq"] > 0

    if "opp_known_hand_ids" in obs_list[0]:
        out["opp_known_hand_ids"] = np.stack(
            [o["opp_known_hand_ids"] for o in obs_list], axis=0
        ).astype(np.int32)
        out["opp_known_hand_meta"] = np.stack(
            [o["opp_known_hand_meta"] for o in obs_list], axis=0
        ).astype(np.float32)
        kh_lens = np.asarray([o["opp_known_hand_lens"] for o in obs_list], dtype=np.int32)
        out["opp_known_hand_mask"] = _make_len_mask(
            kh_lens, out["opp_known_hand_ids"].shape[1]
        )

    return out


def _collate_privileged(
    samples: Sequence[dict[str, Any]],
    belief_vocab_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    priv_list = [s["privileged"] for s in samples]
    opp_hand_ids = np.stack([p["priv_opp_hand_ids"] for p in priv_list], axis=0).astype(np.int32)
    opp_hand_lens = np.asarray([p["priv_opp_hand_lens"] for p in priv_list], dtype=np.int32)
    opp_hand_mask = _make_len_mask(opp_hand_lens, opp_hand_ids.shape[1])

    opp_deck_ids = np.stack([p["priv_opp_deck_ids"] for p in priv_list], axis=0).astype(np.int32)
    opp_deck_counts = np.stack(
        [p["priv_opp_deck_counts"] for p in priv_list], axis=0
    ).astype(np.float32)
    opp_deck_mask = opp_deck_ids > 0

    bsz = opp_hand_ids.shape[0]
    opp_hand_multi_hot = np.zeros((bsz, belief_vocab_size), dtype=np.float32)
    valid_b, valid_s = np.nonzero(opp_hand_mask & (opp_hand_ids > 0))
    clipped_ids = np.clip(opp_hand_ids[valid_b, valid_s], 0, belief_vocab_size - 1)
    opp_hand_multi_hot[valid_b, clipped_ids] = 1.0

    privileged = {
        "opp_hand_ids": opp_hand_ids,
        "opp_hand_mask": opp_hand_mask,
        "opp_deck_ids": opp_deck_ids,
        "opp_deck_counts": opp_deck_counts,
        "opp_deck_mask": opp_deck_mask,
    }
    privileged_targets = {"opp_hand_multi_hot": opp_hand_multi_hot}
    return privileged, privileged_targets


def _collate_options(
    opt_list: Sequence[np.ndarray],
    max_options: int,
    shift_option_slots: bool = True,
) -> dict[str, np.ndarray]:
    batch_size = len(opt_list)
    option_feats = np.zeros((batch_size, max_options, NUM_OPT_CATS), dtype=np.int32)
    option_mask = np.zeros((batch_size, max_options), dtype=bool)
    n_options = np.empty(batch_size, dtype=np.int32)

    for b, opts in enumerate(opt_list):
        n = int(opts.shape[0])
        if n > max_options:
            raise ValueError(
                f"Sample {b} has {n} options, exceeding max_options={max_options}"
            )
        if n > 0:
            option_feats[b, :n] = opts
            option_mask[b, :n] = True
        n_options[b] = n

    if shift_option_slots:
        valid_b, valid_k = np.nonzero(option_mask)
        option_feats[valid_b, valid_k, OPT_SRC_SLOT_COL] += 1
        option_feats[valid_b, valid_k, OPT_DST_SLOT_COL] += 1

    return {
        "option_feats": option_feats,
        "option_mask": option_mask,
        "n_options": n_options,
    }


def _collate_targets(
    samples: Sequence[dict[str, Any]],
    max_options: int,
    n_options: np.ndarray,
) -> dict[str, np.ndarray]:
    batch_size = len(samples)
    raw_actions = np.stack([s["action_indices"] for s in samples], axis=0).astype(
        np.int32
    )
    action_lens = np.asarray([s["action_lens"] for s in samples], dtype=np.int32)
    action_mask = _make_len_mask(action_lens, raw_actions.shape[1]) & (raw_actions >= 0)

    if np.any(action_mask & (raw_actions >= n_options[:, None])):
        raise ValueError("Target action index out of bounds for n_options")

    action_indices = np.where(action_mask, raw_actions, 0).astype(np.int32)
    action_multi_hot = np.zeros((batch_size, max_options), dtype=np.float32)
    b_idx, slot_idx = np.nonzero(action_mask)
    action_multi_hot[b_idx, action_indices[b_idx, slot_idx]] = 1.0

    action_probs = action_multi_hot / np.maximum(
        action_multi_hot.sum(axis=1, keepdims=True), 1.0
    )
    has_choice_mask = n_options > 1
    round_rewards = np.asarray([s["round_reward"] for s in samples], dtype=np.float32)
    win_targets = (round_rewards + 1.0) * 0.5

    return {
        "action_indices": action_indices,
        "action_mask": action_mask,
        "action_lens": action_lens,
        "action_multi_hot": action_multi_hot,
        "action_probs": action_probs,
        "has_choice_mask": has_choice_mask,
        "round_rewards": round_rewards,
        "win_targets": win_targets,
    }


def encoded_step_to_obs_dict(step: EncodedStep) -> dict[str, Any]:
    """Convert an online EncodedStep into the shard obs dictionary layout."""
    return {
        "global_scalars": step.global_scalars,
        "global_cats": step.global_cats,
        "pkm_card_ids": step.pkm_card_ids,
        "pkm_tool_ids": step.pkm_tool_ids,
        "pkm_feats": step.pkm_feats,
        "hand_card_ids": step.hand_card_ids,
        "hand_lens": step.hand_len,
        "self_discard_ids": step.self_discard_ids,
        "self_discard_lens": step.self_discard_len,
        "opp_discard_ids": step.opp_discard_ids,
        "opp_discard_lens": step.opp_discard_len,
        "deck_card_ids_seq": step.deck_card_ids,
        "deck_card_counts": step.deck_card_counts,
        "opp_events": step.opp_events,
        "opp_event_lens": step.opp_event_len,
        "opp_known_hand_ids": step.opp_known_hand_ids,
        "opp_known_hand_meta": step.opp_known_hand_meta,
        "opp_known_hand_lens": step.opp_known_hand_len,
        "min_counts": step.min_count,
        "max_counts": step.max_count,
    }


def collate_encoded_steps(
    steps: Sequence[EncodedStep],
    max_options: int = 64,
    shift_option_slots: bool = True,
    pad_to_batch_size: int | None = None,
) -> dict[str, Any]:
    """Collate online EncodedStep observations into the same PyTree layout as BCCollator."""
    if not steps:
        raise ValueError("steps must be non-empty")
    batch_size = len(steps)
    if pad_to_batch_size is not None and batch_size > pad_to_batch_size:
        raise ValueError(
            f"Received {batch_size} steps, exceeding pad_to_batch_size={pad_to_batch_size}"
        )

    obs = _collate_obs([encoded_step_to_obs_dict(s) for s in steps])
    options = _collate_options(
        [s.option_feats for s in steps],
        max_options=max_options,
        shift_option_slots=shift_option_slots,
    )

    if pad_to_batch_size is not None and batch_size < pad_to_batch_size:
        pad = pad_to_batch_size - batch_size
        obs = _pad_tree_axis0(obs, pad)
        options = _pad_tree_axis0(options, pad)
        batch_mask = np.zeros(pad_to_batch_size, dtype=bool)
        batch_mask[:batch_size] = True
    else:
        batch_mask = np.ones(batch_size, dtype=bool)

    return {
        "obs": obs,
        "options": options,
        "batch_mask": batch_mask,
    }


class BCCollator:
    """Callable batch collator for BC (+ MC value head) producing static-shape NumPy PyTrees."""

    def __init__(
        self,
        max_options: int = 64,
        pad_to_batch_size: int | None = None,
        shift_option_slots: bool = True,
        belief_vocab_size: int = 2048,
    ) -> None:
        if max_options < 1:
            raise ValueError(f"max_options must be >= 1, got {max_options}")
        if pad_to_batch_size is not None and pad_to_batch_size < 1:
            raise ValueError(
                f"pad_to_batch_size must be >= 1, got {pad_to_batch_size}"
            )
        self.max_options = max_options
        self.pad_to_batch_size = pad_to_batch_size
        self.shift_option_slots = shift_option_slots
        self.belief_vocab_size = belief_vocab_size

    def __call__(self, samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not samples:
            raise ValueError("samples must be non-empty")
        batch_size = len(samples)
        if self.pad_to_batch_size is not None and batch_size > self.pad_to_batch_size:
            raise ValueError(
                f"Received {batch_size} samples, exceeding pad_to_batch_size={self.pad_to_batch_size}"
            )

        obs = _collate_obs([s["obs"] for s in samples])
        options = _collate_options(
            [s["option_feats"] for s in samples],
            max_options=self.max_options,
            shift_option_slots=self.shift_option_slots,
        )
        targets = _collate_targets(
            samples,
            max_options=self.max_options,
            n_options=options["n_options"],
        )

        has_priv = all("privileged" in s for s in samples)
        privileged: dict[str, np.ndarray] | None = None
        privileged_targets: dict[str, np.ndarray] | None = None
        if has_priv:
            privileged, privileged_targets = _collate_privileged(
                samples, belief_vocab_size=self.belief_vocab_size
            )

        if self.pad_to_batch_size is not None and batch_size < self.pad_to_batch_size:
            pad = self.pad_to_batch_size - batch_size
            obs = _pad_tree_axis0(obs, pad)
            options = _pad_tree_axis0(options, pad)
            targets = _pad_tree_axis0(targets, pad)
            if privileged is not None and privileged_targets is not None:
                privileged = _pad_tree_axis0(privileged, pad)
                privileged_targets = _pad_tree_axis0(privileged_targets, pad)
            batch_mask = np.zeros(self.pad_to_batch_size, dtype=bool)
            batch_mask[:batch_size] = True
        else:
            batch_mask = np.ones(batch_size, dtype=bool)

        batch: dict[str, Any] = {
            "obs": obs,
            "options": options,
            "targets": targets,
            "batch_mask": batch_mask,
        }
        if privileged is not None and privileged_targets is not None:
            batch["privileged"] = privileged
            batch["privileged_targets"] = privileged_targets
        return batch
