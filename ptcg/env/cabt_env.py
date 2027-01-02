"""Online simulation wrapper around Kaggle's `cabt` Pokémon TCG environment."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ptcg.datasets.parser import EncodedStep, ParserConfig, RoundTracker
from ptcg.utils.helpers import load_deck_csv


@dataclass(frozen=True, slots=True)
class CabtEnvConfig:
    """Configuration for CabtEnv online simulation wrapper."""

    env_name: str = "cabt"
    max_options: int = 64
    deck_paths: tuple[str, str] | None = None
    self_deck_path: str | None = None
    opp_deck_pool_dir: str | None = None
    opp_deck_weighted: bool = True
    seed: int = 67
    parser_cfg: ParserConfig = field(default_factory=ParserConfig)
    debug: bool = False


@dataclass(slots=True)
class EnvStepOutput:
    """Single environment decision point returned by CabtEnv.reset / CabtEnv.step."""

    active_player: int
    encoded_step: EncodedStep | None
    privileged: dict[str, np.ndarray] | None
    rewards: tuple[float, float]
    round_done: bool
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


def decode_action_to_cabt(
    action_indices: np.ndarray | Sequence[int],
    action_mask: np.ndarray | Sequence[bool],
    enc_step: EncodedStep,
    fallback_scores: np.ndarray | Sequence[float] | None = None,
) -> list[int]:
    """Convert autoregressive decoder indices into a legal `cabt` action list."""
    n_total = enc_step.option_feats.shape[0]
    n_raw = n_total - int(enc_step.has_synthetic_pass)
    k_min = max(0, min(int(enc_step.min_count), n_raw))
    picked: list[int] = []
    seen: set[int] = set()

    for idx_val, valid in zip(action_indices, action_mask):
        if not bool(valid):
            continue
        idx = int(idx_val)
        if enc_step.has_synthetic_pass and idx == n_raw:
            if not picked:
                return []
            continue
        if 0 <= idx < n_raw and idx not in seen:
            picked.append(idx)
            seen.add(idx)

    if len(picked) < k_min:
        remaining = [i for i in range(n_raw) if i not in seen]
        if fallback_scores is not None:
            scores_arr = np.asarray(fallback_scores, dtype=np.float32)
            remaining.sort(key=lambda i: (-float(scores_arr[i]), i))
        picked.extend(remaining[: k_min - len(picked)])

    return sorted(picked)


def _default_raw_env_factory(cfg: CabtEnvConfig, decks: list[list[int]]) -> Any:
    try:
        from kaggle_environments import make
    except ImportError as exc:
        raise ImportError(
            "kaggle_environments is required for live `cabt` simulation. "
            "Install `kaggle-environments` or pass `raw_env_factory` for testing."
        ) from exc
    return make(cfg.env_name, debug=cfg.debug)


def _extract_privileged_features(
    opp_obs: dict[str, Any] | None,
    opp_tracker: RoundTracker,
    cfg: ParserConfig,
    expected_round: int | None = None,
) -> dict[str, np.ndarray] | None:
    """Extract training-only privileged opponent hand/deck arrays when available."""
    if not opp_obs:
        return None
    current = opp_obs.get("current")
    if current is None:
        return None
    if expected_round is not None and current.get("round") != expected_round:
        return None
    opp_idx = int(current["yourIndex"])
    opp_me = current["players"][opp_idx]
    opp_hand = opp_me.get("hand")
    if opp_hand is None:
        return None

    hand_ids = np.zeros(cfg.max_hand, dtype=np.int32)
    h_len = min(len(opp_hand), cfg.max_hand)
    for i in range(h_len):
        hand_ids[i] = int(opp_hand[i]["id"])
    hand_mask = np.arange(cfg.max_hand, dtype=np.int32) < h_len

    deck_ids = np.zeros(cfg.max_unique_deck, dtype=np.int32)
    deck_counts = np.zeros(cfg.max_unique_deck, dtype=np.float32)
    d_ids_tmp = np.zeros(cfg.max_unique_deck, dtype=np.int16)
    d_cnt_tmp = np.zeros(cfg.max_unique_deck, dtype=np.float16)
    opp_tracker.fill_unseen_deck(opp_obs, d_ids_tmp, d_cnt_tmp)
    deck_ids[:] = d_ids_tmp
    deck_counts[:] = d_cnt_tmp
    deck_mask = deck_ids > 0

    return {
        "opp_hand_ids": hand_ids,
        "opp_hand_mask": hand_mask,
        "opp_deck_ids": deck_ids,
        "opp_deck_counts": deck_counts,
        "opp_deck_mask": deck_mask,
    }


class CabtEnv:
    """Two-player turn-based wrapper over `kaggle_environments` `cabt` for PPO self-play."""

    def __init__(
        self,
        cfg: CabtEnvConfig = CabtEnvConfig(),
        raw_env_factory: Callable[[CabtEnvConfig, list[list[int]]], Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self._raw_env_factory = raw_env_factory or _default_raw_env_factory
        self._raw_env: Any = None
        self._decks: list[list[int]] | None = None
        self._trackers: tuple[RoundTracker, RoundTracker] | None = None
        self._active_player: int = 0
        self._last_round: int = 1
        self._last_wins: tuple[int, int] = (0, 0)
        self._done: bool = False
        self._rng = np.random.default_rng(cfg.seed)
        self._self_deck_cache: list[int] | None = None
        self._opp_deck_pool: list[tuple[str, list[int]]] | None = None
        self._opp_deck_probs: np.ndarray | None = None
        self._last_opp_deck_name: str | None = None

    def _load_opp_deck_pool(self) -> tuple[list[tuple[str, list[int]]], np.ndarray | None]:
        if self._opp_deck_pool is not None:
            return self._opp_deck_pool, self._opp_deck_probs

        assert self.cfg.opp_deck_pool_dir is not None
        pool_dir = Path(self.cfg.opp_deck_pool_dir)
        csv_paths = sorted(pool_dir.glob("*.csv"))
        if not csv_paths:
            raise ValueError(f"No deck CSV files found in opp_deck_pool_dir={pool_dir}")

        pool = [(p.name, load_deck_csv(p)) for p in csv_paths]
        probs: np.ndarray | None = None
        manifest_path = pool_dir / "manifest.json"
        if self.cfg.opp_deck_weighted and manifest_path.exists():
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            count_by_file = {
                str(entry["file"]): max(float(entry.get("count", 1.0)), 1.0)
                for entry in raw_manifest
                if isinstance(entry, dict) and "file" in entry
            }
            weights = np.asarray(
                [count_by_file.get(name, 1.0) for name, _ in pool],
                dtype=np.float64,
            )
            total_w = float(weights.sum())
            if total_w > 0.0:
                probs = weights / total_w

        self._opp_deck_pool = pool
        self._opp_deck_probs = probs
        return pool, probs

    def _resolve_decks(self, decks: Sequence[Sequence[int]] | None) -> list[list[int]]:
        if decks is not None:
            resolved = [list(map(int, d)) for d in decks]
            if len(resolved) != 2 or any(len(d) != 60 for d in resolved):
                raise ValueError("Expected two 60-card decks")
            self._last_opp_deck_name = None
            return resolved
        if self.cfg.opp_deck_pool_dir is not None:
            if self._self_deck_cache is None:
                if self.cfg.self_deck_path is not None:
                    self._self_deck_cache = load_deck_csv(Path(self.cfg.self_deck_path))
                elif self.cfg.deck_paths is not None:
                    self._self_deck_cache = load_deck_csv(Path(self.cfg.deck_paths[0]))
                else:
                    raise ValueError(
                        "self_deck_path (or deck_paths[0]) must be set when using opp_deck_pool_dir"
                    )
            pool, probs = self._load_opp_deck_pool()
            idx = int(self._rng.choice(len(pool), p=probs))
            opp_name, opp_deck = pool[idx]
            self._last_opp_deck_name = opp_name
            return [list(self._self_deck_cache), list(opp_deck)]
        if self.cfg.deck_paths is not None:
            self._last_opp_deck_name = None
            return [load_deck_csv(Path(p)) for p in self.cfg.deck_paths]
        raise ValueError(
            "Decks must be passed to reset() or configured via cfg.deck_paths or self_deck_path + opp_deck_pool_dir"
        )

    @staticmethod
    def _find_active_player(state: list[dict[str, Any]]) -> int | None:
        for pid in (0, 1):
            if state[pid].get("status") == "ACTIVE":
                return pid
        return None

    @staticmethod
    def _normalize_zero_sum_rewards(r0: float, r1: float) -> tuple[float, float]:
        if r0 > r1:
            return (1.0, -1.0)
        if r1 > r0:
            return (-1.0, 1.0)
        return (0.0, 0.0)

    def _build_step_output(
        self,
        state: list[dict[str, Any]],
        round_done: bool = False,
        round_rewards: tuple[float, float] = (0.0, 0.0),
    ) -> EnvStepOutput:
        active = self._find_active_player(state)
        done = bool(getattr(self._raw_env, "done", False)) or (active is None)
        self._done = done

        if done or active is None:
            r0 = float(state[0].get("reward") or 0.0)
            r1 = float(state[1].get("reward") or 0.0)
            final_rewards = round_rewards if round_done else self._normalize_zero_sum_rewards(r0, r1)
            info: dict[str, Any] = {"round": self._last_round, "wins": self._last_wins}
            if self._last_opp_deck_name is not None:
                info["opp_deck"] = self._last_opp_deck_name
            return EnvStepOutput(
                active_player=self._active_player,
                encoded_step=None,
                privileged=None,
                rewards=final_rewards,
                round_done=True,
                done=True,
                info=info,
            )

        assert self._trackers is not None
        self._active_player = active
        obs = state[active]["observation"]
        opp_obs = state[1 - active].get("observation")

        cur = obs["current"]
        enc_step = self._trackers[active].featurize(obs)
        priv = _extract_privileged_features(
            opp_obs,
            self._trackers[1 - active],
            self.cfg.parser_cfg,
            expected_round=int(cur["round"]),
        )
        self._last_round = int(cur["round"])
        self._last_wins = (int(cur["players"][0]["win"]), int(cur["players"][1]["win"]))

        info = {"round": self._last_round, "wins": self._last_wins}
        if self._last_opp_deck_name is not None:
            info["opp_deck"] = self._last_opp_deck_name

        return EnvStepOutput(
            active_player=active,
            encoded_step=enc_step,
            privileged=priv,
            rewards=round_rewards,
            round_done=round_done,
            done=False,
            info=info,
        )

    def reset(self, decks: Sequence[Sequence[int]] | None = None) -> EnvStepOutput:
        """Reset simulation, initialize RoundTrackers, and return the first decision step."""
        resolved_decks = self._resolve_decks(decks)
        self._decks = resolved_decks
        self._raw_env = self._raw_env_factory(self.cfg, resolved_decks)
        state = self._raw_env.reset()

        # Advance initial deck-selection prompt if cabt opens before first decision
        for _ in range(4):
            active = self._find_active_player(state)
            if active is None:
                break
            obs = state[active].get("observation") or {}
            if obs.get("select") is not None and obs.get("current") is not None:
                break
            actions = [resolved_decks[p] if state[p].get("status") == "ACTIVE" else [] for p in (0, 1)]
            state = self._raw_env.step(actions)

        self._trackers = (
            RoundTracker(resolved_decks[0], self.cfg.parser_cfg),
            RoundTracker(resolved_decks[1], self.cfg.parser_cfg),
        )
        self._last_round = 1
        self._last_wins = (0, 0)
        return self._build_step_output(state)

    def step(self, action: Sequence[int]) -> EnvStepOutput:
        """Submit legal action list for the active player and advance to next decision."""
        if self._raw_env is None or self._done:
            raise RuntimeError("CabtEnv must be reset before calling step()")

        actions: list[list[int]] = [[], []]
        actions[self._active_player] = [int(i) for i in action]

        prev_round = self._last_round
        prev_wins = self._last_wins
        state = self._raw_env.step(actions)

        active = self._find_active_player(state)
        done = bool(getattr(self._raw_env, "done", False)) or (active is None)
        round_done = False
        round_rewards = (0.0, 0.0)

        if done:
            round_done = True
            round_rewards = self._normalize_zero_sum_rewards(
                float(state[0].get("reward") or 0.0),
                float(state[1].get("reward") or 0.0),
            )
        elif active is not None:
            cur = state[active]["observation"]["current"]
            new_round = int(cur["round"])
            if new_round > prev_round:
                round_done = True
                w0, w1 = int(cur["players"][0]["win"]), int(cur["players"][1]["win"])
                if w0 > prev_wins[0]:
                    round_rewards = (1.0, -1.0)
                elif w1 > prev_wins[1]:
                    round_rewards = (-1.0, 1.0)

        return self._build_step_output(state, round_done=round_done, round_rewards=round_rewards)
