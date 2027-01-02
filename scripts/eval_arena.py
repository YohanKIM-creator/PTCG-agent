"""Offline BO3 evaluation arena in `cabt` for model matchups and submit-deck selection."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parents[1]
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from main import DEFAULT_DECK, PTCGAgent  # noqa: E402
from ptcg.utils.helpers import load_deck_csv  # noqa: E402


@dataclass(slots=True)
class MatchResult:
    """Outcome and timing statistics of a single BO3 `cabt` match."""

    match_winner: int | None
    rewards: tuple[float, float]
    round_wins: tuple[int, int]
    steps: tuple[int, int]
    latencies_ms: tuple[list[float], list[float]]
    deck_names: tuple[str, str]
    error: str | None = None


@dataclass(slots=True)
class _AggStats:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    round_wins: int = 0
    round_losses: int = 0
    p0_wins: int = 0
    p0_games: int = 0
    p1_wins: int = 0
    p1_games: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    errors: int = 0


def wilson_ci(wins: float, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute the Wilson score confidence interval (default 95%) for a binomial rate."""
    if total <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, float(wins) / float(total)))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def elo_diff(winrate: float) -> float | None:
    """Convert expected match score in (0, 1) to an Elo difference, or None at 0/1."""
    if winrate <= 0.0 or winrate >= 1.0:
        return None
    return 400.0 * math.log10(winrate / (1.0 - winrate))


def load_deck_pool(
    pool_dir: Path,
    weighted: bool = True,
) -> tuple[list[tuple[str, list[int]]], np.ndarray | None]:
    """Load 60-card deck CSVs and optional `manifest.json` frequency weights."""
    csv_paths = sorted(pool_dir.glob("*.csv"))
    if not csv_paths:
        raise ValueError(f"No deck CSV files found in {pool_dir}")

    pool = [(p.name, load_deck_csv(p)) for p in csv_paths]
    probs: np.ndarray | None = None
    manifest_path = pool_dir / "manifest.json"
    if weighted and manifest_path.exists():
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
    return pool, probs


def clone_agent_for_deck(base: Any, deck: Sequence[int]) -> Any:
    """Shallow-copy a PTCGAgent so seats share compiled JAX params/fn with fresh trackers."""
    clone = copy.copy(base)
    clone.deck = [int(c) for c in deck]
    clone.reset()
    return clone


def _default_raw_env_factory() -> Any:
    try:
        from kaggle_environments import make
    except ImportError as exc:
        raise ImportError(
            "kaggle_environments is required for live `cabt` evaluation. "
            "Install `kaggle-environments` or pass `raw_env_factory`."
        ) from exc
    return make("cabt")


def _summarize_latencies(latencies_ms: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        return {"mean_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "n_timed_steps": 0}
    steady = arr[2:] if arr.size > 3 else arr
    return {
        "mean_ms": float(steady.mean()),
        "p95_ms": float(np.percentile(steady, 95)),
        "max_ms": float(steady.max()),
        "n_timed_steps": int(arr.size),
    }


def play_bo3_match(
    agent0: Any,
    agent1: Any,
    deck0: Sequence[int],
    deck1: Sequence[int],
    *,
    deck_names: tuple[str, str] = ("deck0", "deck1"),
    raw_env_factory: Callable[[], Any] | None = None,
) -> MatchResult:
    """Play a single full BO3 match in `cabt` between `agent0` and `agent1`."""
    factory = raw_env_factory or _default_raw_env_factory
    seats = (clone_agent_for_deck(agent0, deck0), clone_agent_for_deck(agent1, deck1))
    raw_env = factory()
    state = raw_env.reset()

    round_wins = [0, 0]
    steps = [0, 0]
    latencies: tuple[list[float], list[float]] = ([], [])
    error_msgs: list[str] = []

    while not bool(getattr(raw_env, "done", False)):
        actions: list[list[int]] = [[], []]
        any_active = False

        for pid in (0, 1):
            status = state[pid].get("status")
            if status in ("ERROR", "TIMEOUT"):
                error_msgs.append(f"p{pid}:{status}")
            if status != "ACTIVE":
                continue

            any_active = True
            obs = state[pid].get("observation")
            if isinstance(obs, dict) and obs.get("current") is not None:
                players = obs["current"].get("players") or []
                if len(players) >= 2:
                    round_wins[0] = max(round_wins[0], int(players[0].get("win", 0)))
                    round_wins[1] = max(round_wins[1], int(players[1].get("win", 0)))

            t0 = time.perf_counter()
            act = seats[pid].act(obs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            actions[pid] = [int(x) for x in act]

            if isinstance(obs, dict) and obs.get("current") is not None and obs.get("select") is not None:
                steps[pid] += 1
                latencies[pid].append(dt_ms)

        if not any_active:
            break
        state = raw_env.step(actions)

    for pid in (0, 1):
        status = state[pid].get("status")
        if status in ("ERROR", "TIMEOUT"):
            error_msgs.append(f"p{pid}:{status}")
        obs = state[pid].get("observation")
        if isinstance(obs, dict) and obs.get("current") is not None:
            players = obs["current"].get("players") or []
            if len(players) >= 2:
                round_wins[0] = max(round_wins[0], int(players[0].get("win", 0)))
                round_wins[1] = max(round_wins[1], int(players[1].get("win", 0)))

    r0 = float(state[0].get("reward") or 0.0)
    r1 = float(state[1].get("reward") or 0.0)
    if r0 > r1:
        winner: int | None = 0
    elif r1 > r0:
        winner = 1
    else:
        winner = None

    return MatchResult(
        match_winner=winner,
        rewards=(r0, r1),
        round_wins=(round_wins[0], round_wins[1]),
        steps=(steps[0], steps[1]),
        latencies_ms=latencies,
        deck_names=deck_names,
        error=";".join(error_msgs) if error_msgs else None,
    )


def _stats_to_dict(stats: _AggStats, n_matches: int) -> dict[str, Any]:
    score_pts = stats.wins + 0.5 * stats.draws
    winrate = score_pts / n_matches if n_matches > 0 else 0.0
    ci_low, ci_high = wilson_ci(score_pts, n_matches)
    total_rounds = stats.round_wins + stats.round_losses
    round_wr = stats.round_wins / total_rounds if total_rounds > 0 else 0.0
    return {
        "matches": n_matches,
        "wins": stats.wins,
        "draws": stats.draws,
        "losses": stats.losses,
        "winrate": winrate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "elo_diff": elo_diff(winrate),
        "round_wins": stats.round_wins,
        "round_losses": stats.round_losses,
        "round_winrate": round_wr,
        "p0_winrate": (stats.p0_wins / stats.p0_games) if stats.p0_games > 0 else 0.0,
        "p1_winrate": (stats.p1_wins / stats.p1_games) if stats.p1_games > 0 else 0.0,
        "errors": stats.errors,
        **_summarize_latencies(stats.latencies_ms),
    }


def run_matchup(
    agent_a: Any,
    agent_b: Any,
    *,
    name_a: str = "agent_a",
    name_b: str = "agent_b",
    deck_a: Sequence[int] | None = None,
    deck_a_name: str = "default_deck",
    deck_b: Sequence[int] | None = None,
    deck_b_name: str = "default_deck",
    deck_pool: list[tuple[str, list[int]]] | None = None,
    deck_pool_probs: np.ndarray | None = None,
    mirror: bool = False,
    n_matches: int = 20,
    swap_sides: bool = True,
    seed: int = 67,
    raw_env_factory: Callable[[], Any] | None = None,
    progress_every: int = 5,
) -> dict[str, Any]:
    """Run `n_matches` BO3 matches between `agent_a` and `agent_b` with side alternation."""
    rng = np.random.default_rng(seed)
    base_deck_a = list(deck_a) if deck_a is not None else list(DEFAULT_DECK)
    base_deck_b = list(deck_b) if deck_b is not None else list(DEFAULT_DECK)

    paired_samples: dict[int, tuple[str, list[int]]] = {}
    stats = _AggStats()
    match_records: list[dict[str, Any]] = []

    for idx in range(n_matches):
        a_is_p0 = (idx % 2 == 0) if swap_sides else True
        sample_key = (idx // 2) if swap_sides else idx

        if deck_pool is not None:
            if sample_key not in paired_samples:
                pick = int(rng.choice(len(deck_pool), p=deck_pool_probs))
                paired_samples[sample_key] = deck_pool[pick]
            sampled_name, sampled_deck = paired_samples[sample_key]
            if mirror:
                cur_deck_a, cur_name_a = sampled_deck, sampled_name
                cur_deck_b, cur_name_b = sampled_deck, sampled_name
            else:
                cur_deck_a, cur_name_a = base_deck_a, deck_a_name
                cur_deck_b, cur_name_b = sampled_deck, sampled_name
        else:
            cur_deck_a, cur_name_a = base_deck_a, deck_a_name
            cur_deck_b, cur_name_b = base_deck_b, deck_b_name

        if a_is_p0:
            res = play_bo3_match(
                agent_a,
                agent_b,
                cur_deck_a,
                cur_deck_b,
                deck_names=(cur_name_a, cur_name_b),
                raw_env_factory=raw_env_factory,
            )
            a_seat = 0
            a_rw, b_rw = res.round_wins[0], res.round_wins[1]
            a_lat = res.latencies_ms[0]
        else:
            res = play_bo3_match(
                agent_b,
                agent_a,
                cur_deck_b,
                cur_deck_a,
                deck_names=(cur_name_b, cur_name_a),
                raw_env_factory=raw_env_factory,
            )
            a_seat = 1
            a_rw, b_rw = res.round_wins[1], res.round_wins[0]
            a_lat = res.latencies_ms[1]

        a_won = res.match_winner == a_seat
        b_won = res.match_winner == (1 - a_seat)
        if a_won:
            stats.wins += 1
            outcome = "win"
        elif b_won:
            stats.losses += 1
            outcome = "loss"
        else:
            stats.draws += 1
            outcome = "draw"

        if a_seat == 0:
            stats.p0_games += 1
            if a_won:
                stats.p0_wins += 1
        else:
            stats.p1_games += 1
            if a_won:
                stats.p1_wins += 1

        stats.round_wins += a_rw
        stats.round_losses += b_rw
        stats.latencies_ms.extend(a_lat)
        if res.error:
            stats.errors += 1

        match_records.append(
            {
                "match_idx": idx,
                "a_seat": a_seat,
                "outcome": outcome,
                "a_round_wins": a_rw,
                "b_round_wins": b_rw,
                "deck_a": cur_name_a,
                "deck_b": cur_name_b,
                "steps": list(res.steps),
                "error": res.error,
            }
        )

        if progress_every > 0 and ((idx + 1) % progress_every == 0 or idx + 1 == n_matches):
            cur = _stats_to_dict(stats, idx + 1)
            print(
                f"[{name_a} vs {name_b}] {idx + 1}/{n_matches} | "
                f"W-D-L={stats.wins}-{stats.draws}-{stats.losses} | "
                f"WR={cur['winrate']:.1%} (95% CI {cur['ci_low']:.1%}..{cur['ci_high']:.1%})"
            )

    summary = {
        "mode": "matchup",
        "name_a": name_a,
        "name_b": name_b,
        "mirror": mirror,
        "swap_sides": swap_sides,
        "results": _stats_to_dict(stats, n_matches),
        "matches": match_records,
    }
    return summary


def run_deck_tournament(
    agent: Any,
    opp_agent: Any,
    candidate_decks: Sequence[tuple[str, list[int]]],
    opp_deck_pool: list[tuple[str, list[int]]],
    *,
    opp_deck_probs: np.ndarray | None = None,
    matches_per_deck: int = 20,
    swap_sides: bool = True,
    seed: int = 67,
    raw_env_factory: Callable[[], Any] | None = None,
    progress_every: int = 10,
) -> dict[str, Any]:
    """Evaluate candidate submit decks against a shared paired opponent meta-deck sequence."""
    rng = np.random.default_rng(seed)
    n_pairs = (matches_per_deck + 1) // 2 if swap_sides else matches_per_deck
    opp_indices = [int(rng.choice(len(opp_deck_pool), p=opp_deck_probs)) for _ in range(n_pairs)]

    rankings: list[dict[str, Any]] = []
    for cand_name, cand_deck in candidate_decks:
        stats = _AggStats()
        for idx in range(matches_per_deck):
            cand_is_p0 = (idx % 2 == 0) if swap_sides else True
            pair_id = (idx // 2) if swap_sides else idx
            opp_name, opp_deck = opp_deck_pool[opp_indices[pair_id]]

            if cand_is_p0:
                res = play_bo3_match(
                    agent,
                    opp_agent,
                    cand_deck,
                    opp_deck,
                    deck_names=(cand_name, opp_name),
                    raw_env_factory=raw_env_factory,
                )
                seat = 0
                c_rw, o_rw = res.round_wins[0], res.round_wins[1]
                c_lat = res.latencies_ms[0]
            else:
                res = play_bo3_match(
                    opp_agent,
                    agent,
                    opp_deck,
                    cand_deck,
                    deck_names=(opp_name, cand_name),
                    raw_env_factory=raw_env_factory,
                )
                seat = 1
                c_rw, o_rw = res.round_wins[1], res.round_wins[0]
                c_lat = res.latencies_ms[1]

            c_won = res.match_winner == seat
            o_won = res.match_winner == (1 - seat)
            if c_won:
                stats.wins += 1
            elif o_won:
                stats.losses += 1
            else:
                stats.draws += 1

            if seat == 0:
                stats.p0_games += 1
                if c_won:
                    stats.p0_wins += 1
            else:
                stats.p1_games += 1
                if c_won:
                    stats.p1_wins += 1

            stats.round_wins += c_rw
            stats.round_losses += o_rw
            stats.latencies_ms.extend(c_lat)
            if res.error:
                stats.errors += 1

            if progress_every > 0 and ((idx + 1) % progress_every == 0 or idx + 1 == matches_per_deck):
                cur = _stats_to_dict(stats, idx + 1)
                print(
                    f"[deck={cand_name}] {idx + 1}/{matches_per_deck} | "
                    f"W-D-L={stats.wins}-{stats.draws}-{stats.losses} | WR={cur['winrate']:.1%}"
                )

        row = {"deck": cand_name, **_stats_to_dict(stats, matches_per_deck)}
        rankings.append(row)

    rankings.sort(key=lambda r: (-r["winrate"], -r["round_winrate"], r["deck"]))
    return {
        "mode": "deck-tournament",
        "matches_per_deck": matches_per_deck,
        "swap_sides": swap_sides,
        "rankings": rankings,
    }


def _print_matchup_summary(summary: dict[str, Any]) -> None:
    r = summary["results"]
    elo_str = f"{r['elo_diff']:+.1f}" if r["elo_diff"] is not None else "n/a"
    print("\n=== Matchup Summary ===")
    print(f"A: {summary['name_a']} vs B: {summary['name_b']} ({r['matches']} BO3 matches)")
    print(f"W-D-L (A):   {r['wins']}-{r['draws']}-{r['losses']}")
    print(f"BO3 Winrate: {r['winrate']:.2%} [95% CI: {r['ci_low']:.2%} .. {r['ci_high']:.2%}]")
    print(f"Round WR:    {r['round_winrate']:.2%} ({r['round_wins']}-{r['round_losses']})")
    print(f"P0 / P1 WR:  {r['p0_winrate']:.2%} / {r['p1_winrate']:.2%}")
    print(f"Elo diff:    {elo_str}")
    print(
        f"Latency A:   mean={r['mean_ms']:.2f}ms p95={r['p95_ms']:.2f}ms max={r['max_ms']:.2f}ms"
    )
    if r["errors"] > 0:
        print(f"Errors:      {r['errors']}")


def _print_tournament_summary(summary: dict[str, Any]) -> None:
    print("\n=== Deck Tournament Rankings ===")
    header = (
        f"{'Rank':>4}  {'Deck':<20} {'W-D-L':<10} {'BO3 WR':>8} "
        f"{'95% CI':<17} {'Round WR':>9} {'Elo':>7} {'ms/step':>8}"
    )
    print(header)
    print("-" * len(header))
    for rank, row in enumerate(summary["rankings"], start=1):
        wdl = f"{row['wins']}-{row['draws']}-{row['losses']}"
        ci = f"[{row['ci_low']:.1%}, {row['ci_high']:.1%}]"
        elo_s = f"{row['elo_diff']:+.0f}" if row["elo_diff"] is not None else "n/a"
        print(
            f"{rank:>4}  {row['deck']:<20} {wdl:<10} {row['winrate']:>7.1%} "
            f"{ci:<17} {row['round_winrate']:>8.1%} {elo_s:>7} {row['mean_ms']:>7.2f}"
        )


def _resolve_single_deck(deck_arg: Path | None) -> tuple[str, list[int]]:
    if deck_arg is not None:
        return deck_arg.name, load_deck_csv(deck_arg)
    default_csv = _ROOT_DIR / "decks/default_deck.csv"
    if default_csv.exists():
        return default_csv.name, load_deck_csv(default_csv)
    return "DEFAULT_DECK", list(DEFAULT_DECK)


def _resolve_candidate_decks(
    explicit_paths: Sequence[Path] | None,
    pool_dir: Path,
    top_k_meta: int,
    include_default_deck: bool,
) -> list[tuple[str, list[int]]]:
    if explicit_paths:
        return [(p.name, load_deck_csv(p)) for p in explicit_paths]

    seen_resolved: set[Path] = set()
    candidates: list[tuple[str, list[int]]] = []

    if include_default_deck:
        default_csv = _ROOT_DIR / "decks/default_deck.csv"
        if default_csv.exists():
            seen_resolved.add(default_csv.resolve())
            candidates.append((default_csv.name, load_deck_csv(default_csv)))
        else:
            candidates.append(("DEFAULT_DECK", list(DEFAULT_DECK)))

    manifest_path = pool_dir / "manifest.json"
    ordered_files: list[Path] = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest:
            p = pool_dir / str(entry["file"])
            if p.exists():
                ordered_files.append(p)
    else:
        ordered_files = sorted(pool_dir.glob("*.csv"))

    for p in ordered_files[: max(0, top_k_meta)]:
        rp = p.resolve()
        if rp not in seen_resolved:
            seen_resolved.add(rp)
            candidates.append((p.name, load_deck_csv(p)))

    if not candidates:
        raise ValueError("No candidate decks resolved for tournament")
    return candidates


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline BO3 `cabt` evaluation arena.")
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("matchup", help="Evaluate checkpoint A vs checkpoint B in BO3 matches.")
    m.add_argument("--ckpt-a", type=Path, required=True, help="Checkpoint directory for agent A.")
    m.add_argument("--ckpt-b", type=Path, required=True, help="Checkpoint directory for agent B.")
    m.add_argument("--name-a", type=str, default=None, help="Display name for agent A.")
    m.add_argument("--name-b", type=str, default=None, help="Display name for agent B.")
    m.add_argument("--deck-a", type=Path, default=None, help="60-card deck CSV for agent A.")
    m.add_argument("--deck-b", type=Path, default=None, help="60-card deck CSV for agent B.")
    m.add_argument("--deck-pool", type=Path, default=None, help="Optional meta deck pool dir.")
    m.add_argument("--mirror", action="store_true", help="Mirror sampled deck for both agents.")
    m.add_argument("--unweighted", action="store_true", help="Sample deck pool uniformly.")
    m.add_argument("--matches", type=int, default=20, help="Number of BO3 matches.")
    m.add_argument("--seed", type=int, default=67, help="RNG seed for deck sampling.")
    m.add_argument("--no-swap-sides", action="store_true", help="Always keep A as player 0.")
    m.add_argument("--output", type=Path, default=None, help="Optional JSON summary output path.")

    t = sub.add_parser("deck-tournament", help="Rank candidate submit decks vs meta pool.")
    t.add_argument("--ckpt", type=Path, required=True, help="Checkpoint directory for agent.")
    t.add_argument(
        "--opp-ckpt",
        type=Path,
        default=None,
        help="Optional opponent checkpoint (defaults to --ckpt self-play).",
    )
    t.add_argument(
        "--candidate-decks",
        type=Path,
        nargs="+",
        default=None,
        help="Explicit candidate deck CSVs to evaluate.",
    )
    t.add_argument("--top-k-meta", type=int, default=6, help="Top-K meta decks to include.")
    t.add_argument(
        "--no-default-deck",
        action="store_true",
        help="Exclude decks/default_deck.csv unless passed explicitly.",
    )
    t.add_argument(
        "--opp-deck-pool",
        type=Path,
        default=_ROOT_DIR / "decks/meta_pool",
        help="Opponent meta deck pool directory.",
    )
    t.add_argument("--unweighted", action="store_true", help="Sample opponent pool uniformly.")
    t.add_argument("--matches-per-deck", type=int, default=20, help="BO3 matches per candidate.")
    t.add_argument("--seed", type=int, default=67, help="RNG seed for opponent sampling.")
    t.add_argument("--output", type=Path, default=None, help="Optional JSON summary output path.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)

    if args.command == "matchup":
        ckpt_a = args.ckpt_a.resolve()
        ckpt_b = args.ckpt_b.resolve()
        agent_a = PTCGAgent(checkpoint_dir=ckpt_a, deck_path=args.deck_a)
        agent_b = (
            agent_a
            if ckpt_b == ckpt_a
            else PTCGAgent(checkpoint_dir=ckpt_b, deck_path=args.deck_b)
        )

        name_a = args.name_a or args.ckpt_a.parent.parent.name or args.ckpt_a.name
        name_b = args.name_b or args.ckpt_b.parent.parent.name or args.ckpt_b.name
        deck_a_name, deck_a = _resolve_single_deck(args.deck_a)
        deck_b_name, deck_b = _resolve_single_deck(args.deck_b)
        pool, probs = (
            load_deck_pool(args.deck_pool, weighted=not args.unweighted)
            if args.deck_pool is not None
            else (None, None)
        )

        summary = run_matchup(
            agent_a,
            agent_b,
            name_a=name_a,
            name_b=name_b,
            deck_a=deck_a,
            deck_a_name=deck_a_name,
            deck_b=deck_b,
            deck_b_name=deck_b_name,
            deck_pool=pool,
            deck_pool_probs=probs,
            mirror=args.mirror,
            n_matches=args.matches,
            swap_sides=not args.no_swap_sides,
            seed=args.seed,
        )
        _print_matchup_summary(summary)

    else:
        ckpt = args.ckpt.resolve()
        agent = PTCGAgent(checkpoint_dir=ckpt)
        opp_ckpt = args.opp_ckpt.resolve() if args.opp_ckpt is not None else ckpt
        opp_agent = agent if opp_ckpt == ckpt else PTCGAgent(checkpoint_dir=opp_ckpt)

        pool, probs = load_deck_pool(args.opp_deck_pool, weighted=not args.unweighted)
        candidates = _resolve_candidate_decks(
            args.candidate_decks,
            args.opp_deck_pool,
            top_k_meta=args.top_k_meta,
            include_default_deck=not args.no_default_deck,
        )
        summary = run_deck_tournament(
            agent,
            opp_agent,
            candidates,
            pool,
            opp_deck_probs=probs,
            matches_per_deck=args.matches_per_deck,
            seed=args.seed,
        )
        _print_tournament_summary(summary)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved arena summary to {args.output}")


if __name__ == "__main__":
    main()
