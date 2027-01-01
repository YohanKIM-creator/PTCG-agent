"""Parse raw PTCG JSON replays into sharded NPZ files for offline BC training.

Output directory layout under ``output_dir``::

    data/processed/playground/
    ├── train/                                                                                          
    │   ├── shard_000000.npz
    │   └── ...
    ├── val/
    │   ├── shard_000000.npz
    │   └── ...
    └── metadata.json
"""

import json
import logging
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from ptcg.datasets.parser import ParsedTrajectory, ParserConfig, load_replay_file, parse_replay

logger = logging.getLogger(__name__)

# Per-step array fields in ParsedTrajectory concatenated along axis 0
STEP_ARRAY_FIELDS = (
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
    "priv_opp_hand_ids",
    "priv_opp_hand_lens",
    "priv_opp_deck_ids",
    "priv_opp_deck_counts",
    "min_counts",
    "max_counts",
    "action_indices",
    "action_lens",
    "rewards",
    "dones",
)

_WORKER_CFG: ParserConfig | None = None


def _init_worker(parser_cfg: ParserConfig) -> None:
    global _WORKER_CFG
    _WORKER_CFG = parser_cfg


def _parse_episode_worker(
    task: dict[str, Any],
) -> tuple[dict[str, Any], list[ParsedTrajectory], str | None]:
    assert _WORKER_CFG is not None
    try:
        replay = load_replay_file(task["replay_path"], drop_visualize=True)
        return task, parse_replay(replay, _WORKER_CFG), None
    except Exception as exc:
        return task, [], f"{type(exc).__name__}: {exc}"

def iter_parsed(
    records: list[dict[str, Any]],
    parser_cfg: ParserConfig,
    num_workers: int,
) -> Iterator[tuple[dict[str, Any], list[ParsedTrajectory], str | None]]:

    if not records:
        return

    if num_workers <= 1:
        _init_worker(parser_cfg)
        yield from map(_parse_episode_worker, records)
        return

    chunk_size = num_workers * 8
    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(parser_cfg,)
    ) as pool:
        for start in range(0, len(records), chunk_size):
            chunk = records[start : start + chunk_size]
            yield from pool.map(_parse_episode_worker, chunk, chunksize=4)

def _make_offsets(lengths: np.ndarray) -> np.ndarray:
    offsets = np.empty(len(lengths) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    return offsets

def build_shard_arrays(buffered: list[tuple[ParsedTrajectory, dict[str, Any]]]) -> dict[str, np.ndarray]:
    trajs = [t for t, _ in buffered]
    metas = [m for _, m in buffered]
    shard: dict[str, np.ndarray] = {
        name: np.concatenate([getattr(t, name) for t in trajs], axis=0)
        for name in STEP_ARRAY_FIELDS
    }

    # Trajectory boundaries [start, end) and re-indexed Compressed Sparse Row legal options
    traj_lens = np.array([t.rewards.shape[0] for t in trajs], dtype=np.int32)
    opt_counts = np.concatenate([np.diff(t.option_offsets) for t in trajs], axis=0)
    shard["traj_offsets"] = _make_offsets(traj_lens)
    shard["option_offsets"] = _make_offsets(opt_counts)
    shard["option_feats"] = np.concatenate([t.option_feats for t in trajs], axis=0)

    # Per-trajectory metadata (for filtering by winner/rating in dataset.py)
    shard["traj_episode_ids"] = np.array([t.episode_id for t in trajs], dtype=str)
    shard["traj_player_ids"] = np.array([t.player_id for t in trajs], dtype=np.int8)
    shard["traj_round_nums"] = np.array([t.round_num for t in trajs], dtype=np.int8)
    shard["traj_round_rewards"] = np.array([t.round_reward for t in trajs], dtype=np.float32)
    shard["traj_match_rewards"] = np.array([t.match_reward for t in trajs], dtype=np.float32)
    shard["traj_avg_scores"] = np.array([float(m["avg_score"]) for m in metas], dtype=np.float32)
    shard["traj_min_scores"] = np.array([float(m["min_score"]) for m in metas], dtype=np.float32)
    shard["traj_deck_card_ids"] = np.stack([t.deck_card_ids for t in trajs], axis=0)

    return shard
    

def save_shard(
    buffered: list[tuple[ParsedTrajectory, dict[str, Any]]],
    shard_path: Path,
    compress: bool
) -> dict[str, Any]:
    shard = build_shard_arrays(buffered)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    save_fn = np.savez_compressed if compress else np.savez
    save_fn(shard_path, **shard)

    return {"path": str(shard_path), "n_trajectories": len(buffered), "n_steps": int(shard["rewards"].shape[0])}

def process_split(
    split_name: str,
    records: list[dict[str, Any]],
    output_dir: Path,
    parser_cfg: ParserConfig,
    shard_max_steps: int,
    num_workers: int,
    compress: bool
) -> dict[str, Any]:
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    shards_info: list[dict[str, Any]] = []
    buffered: list[tuple[ParsedTrajectory, dict[str, Any]]] = []
    buffered_steps = 0
    shard_idx = 0
    ok = 0
    skipped = 0
    errors = 0

    def _flush():
        nonlocal buffered_steps, shard_idx
        shard_path = split_dir / f"shard_{shard_idx:06d}.npz"
        shards_info.append(save_shard(buffered, shard_path, compress))
        shard_idx += 1  
        buffered.clear()
        buffered_steps = 0

    for meta, trajs, err in tqdm(
        iter_parsed(records, parser_cfg, num_workers),
        total=len(records),
        desc=f"Parsing [{split_name}]",
    ):
        if err is not None:
            errors += 1
            logger.warning("Episode %s failed: %s", meta["episode_id"], err)
            continue
        if not trajs:
            skipped += 1
            continue

        ok += 1
        for traj in trajs:
            buffered.append((traj, meta))
            buffered_steps += int(traj.rewards.shape[0])

        if buffered_steps >= shard_max_steps:
            _flush()

    if buffered:
        _flush()

    n_trajectories = sum(s["n_trajectories"] for s in shards_info)
    n_steps = sum(s["n_steps"] for s in shards_info)
    logger.info(
        "Split '%s': ok=%d skipped=%d errors=%d | %d shards (%d trajectories, %d steps)",
        split_name,
        ok,
        skipped,
        errors,
        len(shards_info),
        n_trajectories,
        n_steps
    )
    return {
        "episodes_ok": ok,
        "episodes_skipped": skipped,
        "episodes_error": errors,
        "n_trajectories": n_trajectories,
        "n_steps": n_steps,
        "shards": shards_info
    }

def split_manifest(df: pd.DataFrame, val_ratio: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    df = df.drop_duplicates(subset=["episode_id"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    
    n_val = int(round(len(df) * val_ratio))
    train_records = df.iloc[perm[n_val:]].to_dict(orient="records") # orient="records" transforms df into a list of row dicts
    val_records = df.iloc[perm[:n_val]].to_dict(orient="records")

    return train_records, val_records
        
    

@hydra.main(config_path="../ptcg/configs", config_name="parse", version_base=None)    
def main(cfg: DictConfig):
    manifest_path = Path(cfg.manifest_path)
    output_dir = Path(cfg.output_dir)

    parser_kwargs = OmegaConf.to_container(cfg.parser, resolve=True)
    parser_cfg = ParserConfig(**parser_kwargs)

    df = pd.read_csv(manifest_path)
    df["episode_id"] = df["episode_id"].astype(str)
    if cfg.max_episodes is not None:
        df = df.head(cfg.max_episodes)
    
    train_records, val_records = split_manifest(df, val_ratio=cfg.val_ratio, seed=cfg.seed)
    logger.info("Loaded %d episodes from %s -> train=%d, val=%d", len(df), manifest_path, len(train_records), len(val_records))

    train_info = process_split(
        split_name="train",
        records=train_records,
        output_dir=output_dir,
        parser_cfg=parser_cfg,
        shard_max_steps=cfg.shard_max_steps,
        num_workers=cfg.num_workers,
        compress=cfg.compress
    )

    val_info = process_split(
        split_name="val",
        records=val_records,
        output_dir=output_dir,
        parser_cfg=parser_cfg,
        shard_max_steps=cfg.shard_max_steps,
        num_workers=cfg.num_workers,
        compress=cfg.compress
    )

    metadata = {
        "manifest_path": str(manifest_path),
        "seed": cfg.seed,
        "val_ratio": cfg.val_ratio,
        "parser_config": asdict(parser_cfg),
        "splits": {
            "train": train_info,
            "val": val_info
        }
    }

    metadata_path = output_dir / "metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved metadata -> %s", metadata_path)

if __name__ == "__main__":
    main()