"""PyTorch-free, pure-NumPy dataset and shard-aware sampler for BC training."""

import json
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ptcg.datasets.parser import ParserConfig

OBS_FIELDS: tuple[str, ...] = (
    "global_scalars",
    "global_cats",
    "pkm_card_ids",
    "pkm_tool_ids",
    "pkm_feats",
    "hand_card_ids",
    "hand_lens",
    "self_discard_ids",
    "self_discard_lens",
    "opp_discard_ids",
    "opp_discard_lens",
    "deck_card_ids_seq",
    "deck_card_counts",
    "opp_events",
    "opp_event_lens",
    "opp_known_hand_ids",
    "opp_known_hand_meta",
    "opp_known_hand_lens",
    "min_counts",
    "max_counts",
)

OPTIONAL_SHARD_FIELDS: tuple[str, ...] = (
    "opp_known_hand_ids",
    "opp_known_hand_meta",
    "opp_known_hand_lens",
)

PRIV_FIELDS: tuple[str, ...] = (
    "priv_opp_hand_ids",
    "priv_opp_hand_lens",
    "priv_opp_deck_ids",
    "priv_opp_deck_counts",
)

SHARD_LOAD_FIELDS: tuple[str, ...] = OBS_FIELDS + (
    "option_feats",
    "option_offsets",
    "action_indices",
    "action_lens",
)

_INDEX_META_FIELDS: tuple[str, ...] = (
    "traj_offsets",
    "option_offsets",
    "action_lens",
    "action_indices",
    "traj_round_rewards",
    "traj_match_rewards",
    "traj_min_scores",
    "traj_avg_scores",
)


@dataclass(frozen=True, slots=True)
class BCDatasetConfig:
    data_dir: Path | str
    split: str = "train"
    max_options: int = 64
    min_score: float | None = 1200.0
    avg_score: float | None = None
    only_winners: bool = False
    winner_metric: Literal["round", "match"] = "round"
    skip_single_option: bool = True
    max_cached_shards: int = 128

    def __post_init__(self) -> None:
        if self.split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {self.split!r}")
        if self.max_options < 1:
            raise ValueError(f"max_options must be >= 1, got {self.max_options}")
        if self.winner_metric not in ("round", "match"):
            raise ValueError(
                f"winner_metric must be 'round' or 'match', got {self.winner_metric!r}"
            )
        if self.max_cached_shards < 1:
            raise ValueError(
                f"max_cached_shards must be >= 1, got {self.max_cached_shards}"
            )


def _resolve_shard_path(data_dir: Path, split: str, entry_path: str) -> Path:
    entry = Path(entry_path)
    local = data_dir / split / entry.name
    if local.exists():
        return local
    if entry.exists():
        return entry
    raise FileNotFoundError(
        f"Shard not found at {local} or {entry}"
    )


class ShardDataset:
    """Map-style pure-NumPy dataset over sharded NPZ files for BC + value training."""

    def __init__(self, cfg: BCDatasetConfig) -> None:
        self.cfg = cfg
        self.data_dir = Path(cfg.data_dir)
        metadata_path = self.data_dir / "metadata.json"
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.parser_cfg = ParserConfig(**metadata["parser_config"])
        shard_entries = metadata["splits"][cfg.split]["shards"]
        self.shard_paths: list[Path] = [
            _resolve_shard_path(self.data_dir, cfg.split, entry["path"])
            for entry in shard_entries
        ]

        shard_ids_list: list[np.ndarray] = []
        local_steps_list: list[np.ndarray] = []
        round_rewards_list: list[np.ndarray] = []
        self._shard_index_ranges: list[tuple[int, int]] = []

        total_raw_steps = 0
        global_offset = 0

        for shard_id, shard_path in enumerate(self.shard_paths):
            with np.load(shard_path) as z:
                meta_arrays = {k: z[k] for k in _INDEX_META_FIELDS}

            traj_offsets = meta_arrays["traj_offsets"]
            option_offsets = meta_arrays["option_offsets"]
            action_lens = meta_arrays["action_lens"]
            action_indices = meta_arrays["action_indices"]
            traj_round_rewards = meta_arrays["traj_round_rewards"]
            traj_match_rewards = meta_arrays["traj_match_rewards"]
            traj_min_scores = meta_arrays["traj_min_scores"]
            traj_avg_scores = meta_arrays["traj_avg_scores"]

            traj_mask = np.ones(len(traj_round_rewards), dtype=bool)
            if cfg.min_score is not None:
                traj_mask &= traj_min_scores >= cfg.min_score
            if cfg.avg_score is not None:
                traj_mask &= traj_avg_scores >= cfg.avg_score
            if cfg.only_winners:
                winner_rewards = (
                    traj_round_rewards
                    if cfg.winner_metric == "round"
                    else traj_match_rewards
                )
                traj_mask &= winner_rewards > 0.0

            traj_lens = np.diff(traj_offsets)
            step_mask = np.repeat(traj_mask, traj_lens)
            step_round_rewards = np.repeat(traj_round_rewards, traj_lens)
            total_raw_steps += len(step_mask)

            if len(step_mask) > 0:
                n_opts = np.diff(option_offsets)
                step_mask &= (n_opts >= 1) & (n_opts <= cfg.max_options)
                if cfg.skip_single_option:
                    step_mask &= n_opts > 1

                act_slots = (
                    np.arange(action_indices.shape[1])[None, :] < action_lens[:, None]
                )
                valid_act_min = np.where(act_slots, action_indices, 0).min(axis=1) >= 0
                valid_act_max = (
                    np.where(act_slots, action_indices, -1).max(axis=1) < n_opts
                )
                step_mask &= (action_lens > 0) & valid_act_min & valid_act_max

            local_idx = np.flatnonzero(step_mask).astype(np.int32)
            n_valid = len(local_idx)
            self._shard_index_ranges.append((global_offset, global_offset + n_valid))
            global_offset += n_valid

            if n_valid > 0:
                shard_ids_list.append(np.full(n_valid, shard_id, dtype=np.int32))
                local_steps_list.append(local_idx)
                round_rewards_list.append(
                    step_round_rewards[local_idx].astype(np.float32)
                )

        self.total_raw_steps = total_raw_steps
        self._shard_ids = (
            np.concatenate(shard_ids_list)
            if shard_ids_list
            else np.empty(0, dtype=np.int32)
        )
        self._local_steps = (
            np.concatenate(local_steps_list)
            if local_steps_list
            else np.empty(0, dtype=np.int32)
        )
        self._round_rewards = (
            np.concatenate(round_rewards_list)
            if round_rewards_list
            else np.empty(0, dtype=np.float32)
        )
        self._cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()

    @property
    def shard_index_ranges(self) -> list[tuple[int, int]]:
        return list(self._shard_index_ranges)

    def clear_cache(self) -> None:
        self._cache.clear()

    def _load_shard(self, shard_id: int) -> dict[str, np.ndarray]:
        if shard_id in self._cache:
            self._cache.move_to_end(shard_id)
            return self._cache[shard_id]

        with np.load(self.shard_paths[shard_id]) as z:
            avail = set(z.files)
            shard = {}
            for k in SHARD_LOAD_FIELDS:
                if k in avail:
                    shard[k] = z[k]
                elif k not in OPTIONAL_SHARD_FIELDS:
                    raise KeyError(f"Missing required field {k!r} in {self.shard_paths[shard_id]}")
            for k in PRIV_FIELDS:
                if k in avail:
                    shard[k] = z[k]

        self._cache[shard_id] = shard
        if len(self._cache) > self.cfg.max_cached_shards:
            self._cache.popitem(last=False)
        return shard

    def __len__(self) -> int:
        return int(self._local_steps.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        total = len(self)
        if idx < 0:
            idx += total
        if idx < 0 or idx >= total:
            raise IndexError(f"Index {idx} out of range for dataset of size {total}")

        shard_id = int(self._shard_ids[idx])
        t = int(self._local_steps[idx])
        shard = self._load_shard(shard_id)

        obs = {k: shard[k][t] for k in OBS_FIELDS if k in shard}
        lo = int(shard["option_offsets"][t])
        hi = int(shard["option_offsets"][t + 1])
        sample: dict[str, Any] = {
            "obs": obs,
            "option_feats": shard["option_feats"][lo:hi],
            "action_indices": shard["action_indices"][t],
            "action_lens": shard["action_lens"][t],
            "round_reward": self._round_rewards[idx],
        }
        if all(k in shard for k in PRIV_FIELDS):
            sample["privileged"] = {k: shard[k][t] for k in PRIV_FIELDS}
        return sample


class ShardAwareBatchSampler:
    """Batch sampler that iterates over sliding windows of shards to prevent cache thrashing."""

    def __init__(
        self,
        dataset: ShardDataset,
        batch_size: int,
        window_shards: int | None = None,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self._shard_ranges = [r for r in dataset.shard_index_ranges if r[1] > r[0]]
        if window_shards is None:
            window_shards = min(
                dataset.cfg.max_cached_shards, max(1, len(self._shard_ranges))
            )
        if window_shards < 1:
            raise ValueError(f"window_shards must be >= 1, got {window_shards}")

        self.batch_size = batch_size
        self.window_shards = window_shards
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self._total = len(dataset)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        if self.drop_last:
            return self._total // self.batch_size
        return (self._total + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        if self._total == 0:
            return

        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1

        if self.shuffle:
            perm = rng.permutation(len(self._shard_ranges))
            ordered_ranges = [self._shard_ranges[int(i)] for i in perm]
        else:
            ordered_ranges = self._shard_ranges

        leftover = np.empty(0, dtype=np.int64)
        for start in range(0, len(ordered_ranges), self.window_shards):
            window = ordered_ranges[start : start + self.window_shards]
            win_idx = np.concatenate(
                [np.arange(lo, hi, dtype=np.int64) for lo, hi in window]
            )
            if self.shuffle:
                rng.shuffle(win_idx)

            pool = np.concatenate([leftover, win_idx]) if leftover.size else win_idx
            n_full = pool.size // self.batch_size
            for i in range(n_full):
                yield pool[i * self.batch_size : (i + 1) * self.batch_size].tolist()
            leftover = pool[n_full * self.batch_size :]

        if not self.drop_last and leftover.size > 0:
            yield leftover.tolist()


def iter_batches(
    dataset: ShardDataset,
    batch_sampler: ShardAwareBatchSampler,
    collator: Callable[[list[dict[str, Any]]], Any],
) -> Iterator[Any]:
    """Pure-NumPy batch iterator pairing ShardDataset, ShardAwareBatchSampler, and collator."""
    for batch_indices in batch_sampler:
        yield collator([dataset[i] for i in batch_indices])
