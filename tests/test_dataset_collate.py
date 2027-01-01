"""Unit and end-to-end tests for ShardDataset, ShardAwareBatchSampler, and BCCollator."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.parse_replays import save_shard
from ptcg.datasets.collate import (
    BCCollator,
    OPT_DST_SLOT_COL,
    OPT_SRC_SLOT_COL,
    collate_encoded_steps,
)
from ptcg.datasets.dataset import (
    BCDatasetConfig,
    OBS_FIELDS,
    ShardAwareBatchSampler,
    ShardDataset,
    iter_batches,
)
from ptcg.datasets.parser import (
    NUM_EVENT_FIELDS,
    NUM_GLOBAL_CATS,
    NUM_GLOBAL_SCALARS,
    NUM_OPT_CATS,
    ParserConfig,
    RoundTracker,
    load_replay_file,
    parse_replay,
)

RAW_REPLAY_DIR = Path(__file__).resolve().parents[1] / "data/raw/playground/daily/2026-12-10"


def _leaf_signature(tree: object) -> object:
    if isinstance(tree, dict):
        return {k: _leaf_signature(v) for k, v in tree.items()}
    if isinstance(tree, np.ndarray):
        return (tree.shape, str(tree.dtype))
    return type(tree).__name__


def _make_synthetic_shard(
    shard_path: Path,
    parser_cfg: ParserConfig,
    traj_specs: list[dict],
) -> dict:
    """Create a synthetic NPZ shard matching scripts/parse_replays.py layout."""
    total_steps = sum(len(t["n_opts"]) for t in traj_specs)
    total_opts = sum(sum(t["n_opts"]) for t in traj_specs)

    n_slots = parser_cfg.n_pkm_slots
    pkm_dim = parser_cfg.pkm_feat_dim

    data = {
        "global_scalars": np.zeros((total_steps, NUM_GLOBAL_SCALARS), dtype=np.float16),
        "global_cats": np.ones((total_steps, NUM_GLOBAL_CATS), dtype=np.int16),
        "pkm_card_ids": np.zeros((total_steps, n_slots), dtype=np.int16),
        "pkm_tool_ids": np.zeros((total_steps, n_slots), dtype=np.int16),
        "pkm_feats": np.zeros((total_steps, n_slots, pkm_dim), dtype=np.float16),
        "hand_card_ids": np.zeros((total_steps, parser_cfg.max_hand), dtype=np.int16),
        "hand_lens": np.zeros(total_steps, dtype=np.int8),
        "self_discard_ids": np.zeros((total_steps, parser_cfg.max_discard), dtype=np.int16),
        "self_discard_lens": np.zeros(total_steps, dtype=np.int8),
        "opp_discard_ids": np.zeros((total_steps, parser_cfg.max_discard), dtype=np.int16),
        "opp_discard_lens": np.zeros(total_steps, dtype=np.int8),
        "deck_card_ids_seq": np.zeros((total_steps, parser_cfg.max_unique_deck), dtype=np.int16),
        "deck_card_counts": np.zeros((total_steps, parser_cfg.max_unique_deck), dtype=np.float16),
        "opp_events": np.zeros((total_steps, parser_cfg.max_opp_events, NUM_EVENT_FIELDS), dtype=np.int16),
        "opp_event_lens": np.zeros(total_steps, dtype=np.int8),
        "min_counts": np.ones(total_steps, dtype=np.int8),
        "max_counts": np.ones(total_steps, dtype=np.int8),
        "action_indices": np.full((total_steps, parser_cfg.max_action_len), -1, dtype=np.int16),
        "action_lens": np.zeros(total_steps, dtype=np.int8),
        "rewards": np.zeros(total_steps, dtype=np.float16),
        "dones": np.zeros(total_steps, dtype=bool),
        "option_feats": np.zeros((total_opts, NUM_OPT_CATS), dtype=np.int16),
    }

    traj_lens = []
    opt_counts = []
    step_idx = 0
    opt_idx = 0

    for spec in traj_specs:
        traj_lens.append(len(spec["n_opts"]))
        for k, (n_opt, acts) in enumerate(zip(spec["n_opts"], spec["actions"])):
            opt_counts.append(n_opt)
            data["pkm_card_ids"][step_idx, 0] = 10 + step_idx
            data["hand_lens"][step_idx] = min(2, parser_cfg.max_hand)
            data["hand_card_ids"][step_idx, :2] = [100 + step_idx, 200 + step_idx]
            data["opp_event_lens"][step_idx] = 1
            data["opp_events"][step_idx, 0, 0] = 3
            data["opp_events"][step_idx, 0, 6] = -30  # negative damage value

            for o in range(n_opt):
                data["option_feats"][opt_idx, 0] = 7
                data["option_feats"][opt_idx, OPT_SRC_SLOT_COL] = -1 if o % 2 == 0 else o % 5
                data["option_feats"][opt_idx, OPT_DST_SLOT_COL] = -1
                opt_idx += 1

            data["action_lens"][step_idx] = len(acts)
            data["action_indices"][step_idx, : len(acts)] = acts
            if k == len(spec["n_opts"]) - 1:
                data["rewards"][step_idx] = spec["round_reward"]
                data["dones"][step_idx] = True
            step_idx += 1

    data["traj_offsets"] = np.concatenate(([0], np.cumsum(traj_lens))).astype(np.int32)
    data["option_offsets"] = np.concatenate(([0], np.cumsum(opt_counts))).astype(np.int32)
    data["traj_round_rewards"] = np.array([t["round_reward"] for t in traj_specs], dtype=np.float32)
    data["traj_match_rewards"] = np.array([t["match_reward"] for t in traj_specs], dtype=np.float32)
    data["traj_min_scores"] = np.array([t["min_score"] for t in traj_specs], dtype=np.float32)
    data["traj_avg_scores"] = np.array([t["avg_score"] for t in traj_specs], dtype=np.float32)

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(shard_path, **data)
    return {
        "path": str(shard_path),
        "n_trajectories": len(traj_specs),
        "n_steps": total_steps,
    }


class TestDatasetAndCollate(unittest.TestCase):
    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            BCDatasetConfig(data_dir=".", split="test")
        with self.assertRaises(ValueError):
            BCDatasetConfig(data_dir=".", max_options=0)
        with self.assertRaises(ValueError):
            BCDatasetConfig(data_dir=".", winner_metric="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BCDatasetConfig(data_dir=".", max_cached_shards=0)
        with self.assertRaises(ValueError):
            BCCollator(max_options=0)
        with self.assertRaises(ValueError):
            BCCollator(pad_to_batch_size=0)

    def test_multiselect_padding_stale_paths_and_lru_cache(self) -> None:
        parser_cfg = ParserConfig()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir = root / "train"
            s0_info = _make_synthetic_shard(
                train_dir / "shard_000000.npz",
                parser_cfg,
                [
                    {
                        "n_opts": [1, 4, 5],
                        "actions": [[0], [1, 3], [0, 2, 4]],
                        "round_reward": 1.0,
                        "match_reward": 1.0,
                        "min_score": 1300.0,
                        "avg_score": 1350.0,
                    },
                    {
                        "n_opts": [3, 6],
                        "actions": [[2], [0]],
                        "round_reward": -1.0,
                        "match_reward": -1.0,
                        "min_score": 1100.0,
                        "avg_score": 1250.0,
                    },
                ],
            )
            s1_info = _make_synthetic_shard(
                train_dir / "shard_000001.npz",
                parser_cfg,
                [
                    {
                        "n_opts": [2, 10, 3],
                        "actions": [[1], [0], [1, 2]],
                        "round_reward": 1.0,
                        "match_reward": -1.0,
                        "min_score": 1250.0,
                        "avg_score": 1300.0,
                    }
                ],
            )

            # Simulate moved directory by writing stale entry["path"] values in metadata.json
            metadata = {
                "manifest_path": "unused.csv",
                "seed": 42,
                "val_ratio": 0.05,
                "parser_config": asdict(parser_cfg),
                "splits": {
                    "train": {
                        "shards": [
                            {**s0_info, "path": "/nonexistent/moved/shard_000000.npz"},
                            {**s1_info, "path": "/nonexistent/moved/shard_000001.npz"},
                        ]
                    },
                    "val": {"shards": []},
                },
            }
            (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

            ds = ShardDataset(
                BCDatasetConfig(
                    data_dir=root,
                    split="train",
                    max_options=8,
                    min_score=1200.0,
                    only_winners=True,
                    winner_metric="round",
                    skip_single_option=True,
                    max_cached_shards=1,
                )
            )
            # Traj 0 (min_score 1300, winner): n_opts [1,4,5] -> skip 1 -> 2 steps
            # Traj 1 (min_score 1100, loser): filtered out
            # Traj 2 (min_score 1250, round winner): n_opts [2,10,3] -> skip 10 (>8) -> 2 steps
            self.assertEqual(len(ds), 4)
            self.assertEqual(ds.total_raw_steps, 8)
            self.assertEqual(ds.shard_index_ranges, [(0, 2), (2, 4)])

            # Verify LRU cache eviction with max_cached_shards=1
            _ = ds[0]
            self.assertEqual(list(ds._cache.keys()), [0])
            _ = ds[2]
            self.assertEqual(list(ds._cache.keys()), [1])
            _ = ds[-1]
            self.assertEqual(list(ds._cache.keys()), [1])
            with self.assertRaises(IndexError):
                _ = ds[4]

            # Collate first 3 samples into padded batch of size 8
            collator = BCCollator(max_options=8, pad_to_batch_size=8, shift_option_slots=True)
            batch = collator([ds[0], ds[1], ds[2]])

            self.assertEqual(batch["batch_mask"].tolist(), [True, True, True] + [False] * 5)
            self.assertEqual(batch["options"]["option_feats"].shape, (8, 8, NUM_OPT_CATS))
            self.assertEqual(batch["obs"]["opp_event_values"].dtype, np.float32)
            self.assertEqual(batch["obs"]["opp_event_values"][0, 0], -30.0)

            # Check shifted option slots: valid rows >= 0, padded rows == 0
            opt_feats = batch["options"]["option_feats"]
            opt_mask = batch["options"]["option_mask"]
            self.assertTrue(np.all(opt_feats[..., OPT_SRC_SLOT_COL] >= 0))
            self.assertTrue(np.all(opt_feats[..., OPT_DST_SLOT_COL] >= 0))
            self.assertTrue(np.all(opt_feats[~opt_mask] == 0))

            # Check multi-select targets for sample 0 ([1, 3]) and sample 1 ([0, 2, 4])
            targets = batch["targets"]
            self.assertEqual(targets["action_lens"][:3].tolist(), [2, 3, 1])
            self.assertEqual(targets["action_indices"][0].tolist(), [1, 3, 0, 0])
            self.assertEqual(targets["action_mask"][0].tolist(), [True, True, False, False])
            self.assertAlmostEqual(float(targets["action_probs"][0].sum()), 1.0, places=6)
            self.assertAlmostEqual(float(targets["action_probs"][0, 1]), 0.5, places=6)
            self.assertAlmostEqual(float(targets["action_probs"][0, 3]), 0.5, places=6)
            self.assertAlmostEqual(float(targets["action_probs"][1, 4]), 1.0 / 3.0, places=6)
            self.assertTrue(np.all(targets["win_targets"][:3] == 1.0))
            self.assertTrue(np.all(targets["win_targets"][3:] == 0.0))

            # Sampler coverage & determinism
            sampler = ShardAwareBatchSampler(
                ds, batch_size=3, window_shards=1, shuffle=True, drop_last=False, seed=123
            )
            self.assertEqual(len(sampler), 2)
            sampler.set_epoch(0)
            batches_a = list(sampler)
            sampler.set_epoch(0)
            batches_b = list(sampler)
            self.assertEqual(batches_a, batches_b)
            flat = [i for b in batches_a for i in b]
            self.assertEqual(sorted(flat), [0, 1, 2, 3])

            # Overflow check in collator
            bad_sample = ds[0]
            bad_sample["option_feats"] = np.zeros((9, NUM_OPT_CATS), dtype=np.int16)
            with self.assertRaises(ValueError):
                collator([bad_sample])

    def test_end_to_end_real_replays(self) -> None:
        replay_files = sorted(RAW_REPLAY_DIR.glob("*.json"))[:3]
        if not replay_files:
            self.skipTest(f"No replay files found in {RAW_REPLAY_DIR}")

        parser_cfg = ParserConfig()
        buffered = []
        first_obs = None
        first_deck = None

        for path in replay_files:
            replay = load_replay_file(path, drop_visualize=True)
            if first_obs is None:
                steps = replay["steps"]
                first_deck = np.asarray(steps[1][0]["action"], dtype=np.int16)
                for step in steps[1:-1]:
                    if step[0]["status"] == "ACTIVE":
                        first_obs = step[0]["observation"]
                        break
            trajs = parse_replay(replay, parser_cfg)
            meta = {"avg_score": 1350.0, "min_score": 1250.0}
            for t in trajs:
                buffered.append((t, meta))

        self.assertGreater(len(buffered), 0)
        self.assertIsNotNone(first_obs)
        self.assertIsNotNone(first_deck)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            half = max(1, len(buffered) // 2)
            s0 = save_shard(buffered[:half], root / "train/shard_000000.npz", compress=True)
            s1 = save_shard(buffered[half:], root / "train/shard_000001.npz", compress=True)
            metadata = {
                "manifest_path": "real_test.csv",
                "seed": 0,
                "val_ratio": 0.0,
                "parser_config": asdict(parser_cfg),
                "splits": {
                    "train": {
                        "episodes_ok": len(replay_files),
                        "episodes_skipped": 0,
                        "episodes_error": 0,
                        "n_trajectories": len(buffered),
                        "n_steps": s0["n_steps"] + s1["n_steps"],
                        "shards": [s0, s1],
                    },
                    "val": {
                        "episodes_ok": 0,
                        "episodes_skipped": 0,
                        "episodes_error": 0,
                        "n_trajectories": 0,
                        "n_steps": 0,
                        "shards": [],
                    },
                },
            }
            (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

            ds = ShardDataset(
                BCDatasetConfig(
                    data_dir=root,
                    split="train",
                    max_options=64,
                    min_score=1200.0,
                    only_winners=False,
                    skip_single_option=False,
                    max_cached_shards=2,
                )
            )
            self.assertGreater(len(ds), 0)

            batch_size = 16
            sampler = ShardAwareBatchSampler(
                ds, batch_size=batch_size, shuffle=True, drop_last=True, seed=7
            )
            collator = BCCollator(max_options=64, shift_option_slots=True)

            signatures = []
            for batch in iter_batches(ds, sampler, collator):
                signatures.append(_leaf_signature(batch))
                # No NaN or Inf in float arrays
                for key in ("global_scalars", "pkm_feats", "deck_card_counts", "opp_event_values"):
                    arr = batch["obs"][key]
                    self.assertTrue(np.all(np.isfinite(arr)), f"Non-finite in {key}")
                for key in ("action_multi_hot", "action_probs", "round_rewards", "win_targets"):
                    arr = batch["targets"][key]
                    self.assertTrue(np.all(np.isfinite(arr)), f"Non-finite in {key}")

                # Non-negative IDs in embedding inputs
                for key in (
                    "global_cats",
                    "pkm_card_ids",
                    "pkm_tool_ids",
                    "hand_card_ids",
                    "self_discard_ids",
                    "opp_discard_ids",
                    "deck_card_ids_seq",
                    "opp_event_cats",
                ):
                    self.assertTrue(np.all(batch["obs"][key] >= 0), f"Negative ID in {key}")

                opt_feats = batch["options"]["option_feats"]
                self.assertTrue(np.all(opt_feats >= 0))

                # Target consistency with option_mask
                opt_mask = batch["options"]["option_mask"]
                multi_hot = batch["targets"]["action_multi_hot"]
                probs = batch["targets"]["action_probs"]
                self.assertTrue(np.all((multi_hot > 0) <= opt_mask))
                self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-6))

            self.assertGreater(len(signatures), 0)
            for sig in signatures[1:]:
                self.assertEqual(sig, signatures[0])

            # Online EncodedStep collation must match offline obs & options schema/dtypes
            tracker = RoundTracker(first_deck, parser_cfg)
            enc_step = tracker.featurize(first_obs)
            online_batch = collate_encoded_steps(
                [enc_step],
                max_options=64,
                shift_option_slots=True,
                pad_to_batch_size=batch_size,
            )
            offline_batch = collator([ds[i] for i in range(batch_size)])
            self.assertEqual(
                _leaf_signature(online_batch["obs"]),
                _leaf_signature(offline_batch["obs"]),
            )
            self.assertEqual(
                _leaf_signature(online_batch["options"]),
                _leaf_signature(offline_batch["options"]),
            )
            self.assertEqual(online_batch["batch_mask"].tolist(), [True] + [False] * (batch_size - 1))
            self.assertEqual(set(ds[0]["obs"].keys()), set(OBS_FIELDS))


if __name__ == "__main__":
    unittest.main()
