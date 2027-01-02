"""Kaggle `cabt` inference agent and local replay dry-run CLI for PTCG."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any

if "__file__" in globals():
    _ROOT_DIR = Path(__file__).resolve().parent
elif Path("/kaggle_simulations/agent").exists():
    _ROOT_DIR = Path("/kaggle_simulations/agent")
else:
    _ROOT_DIR = Path.cwd().resolve()
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

import jax  # noqa: E402
import numpy as np  # noqa: E402

from ptcg.datasets.collate import collate_encoded_steps  # noqa: E402
from ptcg.datasets.parser import (  # noqa: E402
    ParserConfig,
    RoundTracker,
    load_replay_file,
    select_top_k_action,
)
from ptcg.env.cabt_env import decode_action_to_cabt  # noqa: E402
from ptcg.model import (  # noqa: E402
    BaselineModelConfig,
    BaselinePolicyValueNet,
    PTCGFormer,
    PTCGFormerConfig,
)
from ptcg.utils.checkpoint import load_checkpoint  # noqa: E402
from ptcg.utils.helpers import load_deck_csv, to_jax_tree  # noqa: E402

logger = logging.getLogger(__name__)

# Top-rated (1523 ELO) winning 60-card deck from replay 130159640
DEFAULT_DECK: tuple[int, ...] = (
    2, 2, 2, 2, 5, 5, 5, 5, 7, 7, 31, 112, 112, 119, 119, 119, 119, 120, 120, 120,
    120, 121, 121, 121, 140, 235, 235, 1071, 1080, 1086, 1086, 1086, 1086, 1097, 1097,
    1120, 1120, 1120, 1120, 1121, 1121, 1121, 1152, 1152, 1152, 1152, 1182, 1182, 1182,
    1198, 1198, 1198, 1213, 1213, 1227, 1227, 1227, 1227, 1256, 1260,
)

OPTION_BUCKETS: tuple[int, ...] = (16, 32, 64, 96, 128)

_DEFAULT_CHECKPOINT_CANDIDATES: tuple[str, ...] = (
    "checkpoint",
    "checkpoints/best",
    "checkpoints/last",
    "outputs/ptcg_former/checkpoints/best",
    "outputs/ptcg_former/checkpoints/last",
    "outputs/baseline/checkpoints/best",
    "outputs/baseline/checkpoints/last",
)

_DEFAULT_DECK_CANDIDATES: tuple[str, ...] = (
    "deck.csv",
    "deck.txt",
    "decks/default_deck.csv",
    "data/deck.csv",
)


def _filter_dataclass_kwargs(cls: type[Any], raw: dict[str, Any]) -> dict[str, Any]:
    valid_names = {f.name for f in fields(cls)}
    return {k: v for k, v in raw.items() if k in valid_names}


def _has_checkpoint_weights(path: Path) -> bool:
    return (path / "params.npz").exists() or (path / "params").exists()


def _resolve_checkpoint_dir(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not _has_checkpoint_weights(path):
            raise FileNotFoundError(
                f"Checkpoint weights (params.npz or params/) not found at {path}"
            )
        return path

    env_dir = os.environ.get("PTCG_CHECKPOINT_DIR")
    if env_dir:
        path = Path(env_dir)
        if not _has_checkpoint_weights(path):
            raise FileNotFoundError(
                f"PTCG_CHECKPOINT_DIR={env_dir!r} does not contain params.npz or params/"
            )
        return path

    bases = [_ROOT_DIR]
    cwd = Path.cwd().resolve()
    if cwd != _ROOT_DIR:
        bases.append(cwd)

    checked: list[Path] = []
    for base in bases:
        for rel in _DEFAULT_CHECKPOINT_CANDIDATES:
            cand = base / rel
            checked.append(cand)
            if _has_checkpoint_weights(cand):
                return cand

    searched = ", ".join(str(p) for p in checked)
    raise FileNotFoundError(
        f"No checkpoint found. Pass checkpoint_dir or set PTCG_CHECKPOINT_DIR. Checked: {searched}"
    )


def _resolve_deck(
    explicit: str | Path | None = None,
    ckpt_config: dict[str, Any] | None = None,
) -> list[int]:
    if explicit is not None:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"Deck file not found: {path}")
        return load_deck_csv(path)

    env_deck = os.environ.get("PTCG_DECK_PATH")
    if env_deck:
        path = Path(env_deck)
        if not path.exists():
            raise FileNotFoundError(f"PTCG_DECK_PATH={env_deck!r} not found")
        return load_deck_csv(path)

    bases = [_ROOT_DIR]
    cwd = Path.cwd().resolve()
    if cwd != _ROOT_DIR:
        bases.append(cwd)

    for base in bases:
        for rel in _DEFAULT_DECK_CANDIDATES:
            cand = base / rel
            if cand.exists():
                return load_deck_csv(cand)

    if ckpt_config:
        deck_paths = (ckpt_config.get("env") or {}).get("deck_paths")
        if isinstance(deck_paths, (list, tuple)) and deck_paths:
            cand = Path(deck_paths[0])
            if not cand.is_absolute():
                cand = _ROOT_DIR / cand
            if cand.exists():
                return load_deck_csv(cand)

    return list(DEFAULT_DECK)


def _build_model_from_config(ckpt_config: dict[str, Any]) -> PTCGFormer | BaselinePolicyValueNet:
    model_cfg = dict(ckpt_config.get("model") or {})
    default_name = "ptcg_former" if "num_layers" in model_cfg else "baseline"
    model_name = str(model_cfg.pop("name", default_name)).lower()
    if model_name in ("ptcg_former", "former", "main"):
        return PTCGFormer(cfg=PTCGFormerConfig(**_filter_dataclass_kwargs(PTCGFormerConfig, model_cfg)))
    if model_name == "baseline":
        return BaselinePolicyValueNet(
            cfg=BaselineModelConfig(**_filter_dataclass_kwargs(BaselineModelConfig, model_cfg))
        )
    raise ValueError(f"Unknown model.name={model_name!r} in checkpoint config")


def _build_parser_config(ckpt_config: dict[str, Any], params: dict[str, Any]) -> ParserConfig:
    parser_dict = ckpt_config.get("parser")
    if isinstance(parser_dict, dict) and parser_dict:
        return ParserConfig(**_filter_dataclass_kwargs(ParserConfig, parser_dict))

    # Legacy Baseline checkpoints without saved parser metadata: infer rolling event window
    opp_ev = params.get("opp_event_pos")
    if isinstance(opp_ev, dict) and "embedding" in opp_ev:
        max_ev = int(opp_ev["embedding"].shape[0])
        return ParserConfig(max_opp_events=max_ev)
    return ParserConfig()


def _bucket_options(n_opts: int) -> int:
    target = max(1, int(n_opts))
    for bucket in OPTION_BUCKETS:
        if target <= bucket:
            return bucket
    return target


def _sanitize_action(
    action: Sequence[int],
    n_raw: int,
    min_count: int,
    max_count: int,
) -> list[int]:
    if n_raw <= 0:
        return []
    k_min = max(0, min(int(min_count), n_raw))
    k_max = max(k_min, min(int(max_count), n_raw))

    cleaned: list[int] = []
    seen: set[int] = set()
    for val in action:
        idx = int(val)
        if 0 <= idx < n_raw and idx not in seen:
            cleaned.append(idx)
            seen.add(idx)
            if len(cleaned) >= k_max:
                break

    if len(cleaned) < k_min:
        for i in range(n_raw):
            if i not in seen:
                cleaned.append(i)
                seen.add(i)
                if len(cleaned) >= k_min:
                    break

    return sorted(cleaned)


def _fast_legal_fallback(select: dict[str, Any]) -> list[int]:
    raw_opts = select.get("option") or []
    n_raw = len(raw_opts)
    min_c = int(select.get("minCount", 0))
    max_c = int(select.get("maxCount", min_c))
    if min_c <= 0 or n_raw <= 0:
        return []
    return list(range(min(min_c, max_c, n_raw)))


class PTCGAgent:
    """Stateful Kaggle `cabt` inference agent wrapping PTCGFormer or BaselinePolicyValueNet."""

    def __init__(
        self,
        checkpoint_dir: str | Path | None = None,
        deck_path: str | Path | None = None,
        *,
        min_time_buffer_sec: float = 5.0,
    ) -> None:
        self.checkpoint_dir = _resolve_checkpoint_dir(checkpoint_dir)
        self.params, self.ckpt_config, self.ckpt_metrics = load_checkpoint(
            self.checkpoint_dir, inference_only=True
        )
        self.model = _build_model_from_config(self.ckpt_config)
        self.is_ptcg_former = isinstance(self.model, PTCGFormer)
        self.parser_cfg = _build_parser_config(self.ckpt_config, self.params)
        self.deck = _resolve_deck(deck_path, self.ckpt_config)

        data_cfg = self.ckpt_config.get("data") or {}
        collator_cfg = data_cfg.get("train_collator") or {}
        default_shift = self.model.cfg.shift_option_slots if self.is_ptcg_former else True
        self.shift_option_slots = bool(collator_cfg.get("shift_option_slots", default_shift))
        self.min_time_buffer_sec = float(min_time_buffer_sec)

        self._tracker = RoundTracker(self.deck, self.parser_cfg)
        self._use_ar = self.is_ptcg_former and self.model.cfg.use_ar_decoder
        self._infer_fn = self._compile_infer_fn()

    def _compile_infer_fn(self) -> Any:
        model = self.model
        params = self.params
        use_ar = self._use_ar

        if use_ar:
            @jax.jit
            def _infer_ar(
                obs: dict[str, jax.Array], options: dict[str, jax.Array]
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                dec = model.apply(
                    {"params": params},
                    obs,
                    options,
                    rng=None,
                    deterministic=True,
                    method=PTCGFormer.decode_actions,
                )
                return dec["actions"][0], dec["action_mask"][0], dec["win_prob"][0]

            return _infer_ar

        @jax.jit
        def _infer_logits(
            obs: dict[str, jax.Array], options: dict[str, jax.Array]
        ) -> tuple[jax.Array, jax.Array]:
            out = model.apply(
                {"params": params},
                obs,
                options,
                deterministic=True,
            )
            return out["logits"][0], out["win_prob"][0]

        return _infer_logits

    def reset(self) -> None:
        """Reset per-match RoundTracker state."""
        self._tracker = RoundTracker(self.deck, self.parser_cfg)

    def act(self, obs: Any, config: Any = None) -> list[int]:
        """Choose a legal `cabt` action (60-card deck on step 0, option indices thereafter)."""
        del config
        if obs is None or obs.get("current") is None or obs.get("select") is None:
            self.reset()
            return list(self.deck)

        select = obs["select"]
        raw_opts = select.get("option") or []
        n_raw = len(raw_opts)
        min_c = int(select.get("minCount", 0))
        max_c = int(select.get("maxCount", min_c))

        # Always featurize first so RoundTracker updates opp_events & opp_known_hand from obs["logs"]
        enc_step = self._tracker.featurize(obs)

        if n_raw == 0:
            return []
        if n_raw == 1 and min_c == 1:
            return [0]

        rem_time = obs.get("remainingOverageTime")
        if rem_time is not None and float(rem_time) < self.min_time_buffer_sec:
            return _fast_legal_fallback(select)

        bucket_k = _bucket_options(enc_step.option_feats.shape[0])
        np_batch = collate_encoded_steps(
            [enc_step],
            max_options=bucket_k,
            shift_option_slots=self.shift_option_slots,
        )
        jax_batch = to_jax_tree(np_batch)

        try:
            if self._use_ar:
                act_idx, act_mask, _ = self._infer_fn(jax_batch["obs"], jax_batch["options"])
                act_np = np.asarray(jax.device_get(act_idx))
                mask_np = np.asarray(jax.device_get(act_mask))
                raw_action = decode_action_to_cabt(act_np, mask_np, enc_step)
            else:
                logits, _ = self._infer_fn(jax_batch["obs"], jax_batch["options"])
                scores = np.asarray(jax.device_get(logits), dtype=np.float32)
                raw_action = select_top_k_action(scores, enc_step)
        except Exception as exc:
            logger.warning("Inference fallback triggered due to %s: %s", type(exc).__name__, exc)
            return _fast_legal_fallback(select)

        return _sanitize_action(raw_action, n_raw=n_raw, min_count=min_c, max_count=max_c)


def _dry_run_replay(
    agent_inst: PTCGAgent,
    replay_path: Path,
    player_id: int = 0,
    max_steps: int | None = None,
) -> None:
    replay = load_replay_file(replay_path, drop_visualize=True)
    steps = replay["steps"]

    # Sync deck to the replay player's actual deck if available at step 1
    if len(steps) > 1:
        raw_deck = steps[1][player_id].get("action")
        if isinstance(raw_deck, dict):
            raw_deck = raw_deck.get("action")
        if isinstance(raw_deck, list) and len(raw_deck) == 60:
            agent_inst.deck = [int(c) for c in raw_deck]
    agent_inst.reset()

    latencies_ms: list[float] = []
    n_active = 0
    for t, step in enumerate(steps):
        if step[player_id].get("status") != "ACTIVE":
            continue
        obs = step[player_id].get("observation")
        t0 = time.perf_counter()
        action = agent_inst.act(obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        n_active += 1

        if obs is None or obs.get("current") is None or obs.get("select") is None:
            assert len(action) == 60 and all(isinstance(x, int) for x in action), (
                f"Step {t}: expected 60-card deck, got len={len(action)}"
            )
        else:
            sel = obs["select"]
            n_raw = len(sel.get("option") or [])
            k_min = max(0, min(int(sel["minCount"]), n_raw))
            k_max = max(k_min, min(int(sel["maxCount"]), n_raw))
            assert k_min <= len(action) <= k_max, (
                f"Step {t}: action len {len(action)} outside [{k_min}, {k_max}]"
            )
            assert len(set(action)) == len(action) and all(0 <= a < n_raw for a in action), (
                f"Step {t}: illegal indices {action} for n_raw={n_raw}"
            )

        if max_steps is not None and n_active >= max_steps:
            break

    arr = np.asarray(latencies_ms, dtype=np.float64)
    # Exclude first-step XLA JIT warmup from steady-state stats if multiple steps ran
    steady = arr[2:] if len(arr) > 3 else arr
    print(
        f"Dry-run complete: replay={replay_path.name} player={player_id} "
        f"active_steps={n_active} legal=100.0% | "
        f"steady_ms mean={steady.mean():.2f} p95={np.percentile(steady, 95):.2f} max={steady.max():.2f}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PTCGAgent inference dry-run on a replay JSON.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Orbax checkpoint directory.")
    parser.add_argument("--deck", type=Path, default=None, help="Optional 60-card deck CSV/TXT path.")
    parser.add_argument("--replay", type=Path, required=True, help="Path to raw Kaggle replay JSON.")
    parser.add_argument("--player", type=int, default=0, choices=(0, 1), help="Player index to emulate.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on active steps.")
    return parser.parse_args()


_AGENT: PTCGAgent | None = None


def _get_agent() -> PTCGAgent:
    global _AGENT
    if _AGENT is None:
        _AGENT = PTCGAgent()
    return _AGENT


def agent(obs: Any, config: Any = None) -> list[int]:
    """Kaggle `cabt` submission entrypoint (must remain the last top-level function)."""
    return _get_agent().act(obs, config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = _parse_args()
    inst = PTCGAgent(checkpoint_dir=args.checkpoint, deck_path=args.deck)
    _dry_run_replay(inst, replay_path=args.replay, player_id=args.player, max_steps=args.max_steps)
