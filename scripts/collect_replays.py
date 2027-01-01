"""Collect offline PTCG match replays from Kaggle daily episode datasets.

Directory layout under ``data/``::

    data/
    └── raw/
        └── playground/                         <-- output_dir (from collect.yaml)
            ├── daily/
            │   ├── 2026-12-23/                 <-- day_dir (downloaded daily archive)
            │   │   ├── manifest.csv            # episode_id, avg_score, min_score, ...
            │   │   ├── 98123456.json           # raw match replays
            │   │   └── ...
            │   └── 2026-12-22/                 <-- another day_dir
            │       └── ...
            │
            └── collected_manifest.csv          <-- final filtered manifest of all matches
"""

import logging
import subprocess
from pathlib import Path
from typing import Any
import hydra
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm
from omegaconf import DictConfig
from datetime import date, timedelta

logger = logging.getLogger(__name__) # for debagging; __name__ = "scripts.collect_replays"

def download_kaggle_dataset(slug, target_dir):
    # slug -- datasets name
    # target_dir -- path to saving directory
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", slug, "--path", str(target_dir), "--unzip"]
    logger.info("Downloading %s -> %s", slug, target_dir)
    res = subprocess.run(cmd, capture_output=True, text=True) # res.stdout, .returncode, .stderr, .args
    if res.returncode != 0:
        raise RuntimeError(f"Loading error {slug}:\n{res.stderr or res.stdout}")
    

def filter_day_replays(
    day_dir: Path,
    date_str: str,
    min_rating: float,
    max_per_day: int | None = None,
    require_both: bool = True
) -> list[dict[str, Any]]:
    """
    day_dir -> path to daily dataset with replayes
    date_str -> the date of dataset
    max_per_day -> maximum number of saved matches per day
    require_both = True -> saving match if only min(p1_rating, p2_rating) >= min_rating
    require_both = False -> saving match if only avg_rating >= min_rating 
    """
    # manifest.csv.columns = [episode_id, create_time, avg_score, min_score, sum_score, agent_count, size_bytes]
    file_map = {p.name.removesuffix(".json"): p for p in day_dir.rglob("*.json")}
    df = pd.read_csv(day_dir / "manifest.csv")
    df["episode_id"] = df["episode_id"].astype(str)
    df = df[df["episode_id"].isin(file_map)]

    if min_rating > 0:
        score_col = "min_score" if require_both else "avg_score"
        df = df[df[score_col] >= min_rating]

    df = df.sort_values("avg_score", ascending=False)
    if max_per_day is not None:
        df = df.head(max_per_day)

    logger.info("Day %s: selected %d replays", date_str, len(df))

    return [
        {
            "episode_id": row.episode_id,
            "replay_path": str(file_map[row.episode_id]),
            "date": date_str,
            "avg_score": float(row.avg_score),
            "min_score": float(row.min_score)
        }
        for row in df.itertuples(index=False)
    ]

@hydra.main(config_path="../ptcg/configs", config_name="collect", version_base=None)
def main(cfg: DictConfig):
    load_dotenv()

    start = date.fromisoformat(cfg.start_date)
    end = date.fromisoformat(cfg.end_date)
    if start > end:
        raise ValueError(f"start_date ({start}) must be <= end_date ({end})")

    dates = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    logger.info("Target dates (%d): %s .. %s", len(dates), dates[0], dates[-1])

    daily_root = Path(cfg.output_dir) / "daily"
    records: list[dict[str, Any]] = []
    for date_str in tqdm(dates, desc="Collecting daily replays"):
        day_dir = daily_root / date_str
        slug = f"{cfg.daily_prefix}{date_str}"
        if (day_dir / "manifest.csv").exists():
            logger.info("Day %s: using cached directory %s", date_str, day_dir)
        else:
            try:
                download_kaggle_dataset(slug, day_dir)
            except RuntimeError as exc:
                logger.warning("Day %s skipped (%s)", date_str, exc)
                continue

        records.extend(
            filter_day_replays(
                day_dir=day_dir,
                date_str=date_str,
                min_rating=cfg.min_rating,
                max_per_day=cfg.max_per_day,
                require_both=cfg.require_both,
            )
        )
    manifest_path = Path(cfg.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    result_df = (
        pd.DataFrame(records).drop_duplicates(subset=["episode_id"])
        if records
        else pd.DataFrame(columns=["episode_id", "replay_path", "date", "avg_score", "min_score"])
    )
    result_df.to_csv(manifest_path, index=False)
    
    logger.info("Collected %d unique replays -> %s", len(result_df), manifest_path)

if __name__ == "__main__":
    main()