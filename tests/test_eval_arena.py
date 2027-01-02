"""Fast unit tests for scripts/eval_arena.py using lightweight mock agents and BO3 `cabt` env."""

import unittest
from pathlib import Path

from scripts.eval_arena import (
    _resolve_candidate_decks,
    elo_diff,
    load_deck_pool,
    play_bo3_match,
    run_deck_tournament,
    run_matchup,
    wilson_ci,
)


class _DummyAgent:
    """Lightweight agent supporting shallow copy + reset() and returning deck on step 0."""

    def __init__(self, marker: int, deck: list[int] | None = None) -> None:
        self.marker = marker
        self.deck = list(deck) if deck is not None else [1] * 60
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def act(self, obs: dict | None, config: object = None) -> list[int]:
        del config
        if obs is None or obs.get("current") is None or obs.get("select") is None:
            self.reset()
            return list(self.deck)
        return [self.marker]


class _MockArenaCabtEnv:
    """Mock BO3 `cabt` simulator supporting simultaneous/sequential deck submit and score rules."""

    def __init__(
        self,
        *,
        winner_rule: str = "first_card_id",
        simultaneous_deck_submit: bool = True,
        decision_steps: int = 4,
    ) -> None:
        self.winner_rule = winner_rule
        self.simultaneous_deck_submit = simultaneous_deck_submit
        self.decision_steps = decision_steps
        self.submitted_decks: list[list[int] | None] = [None, None]
        self.step_idx = 0
        self.wins = [0, 0]
        self.done = False

    def _obs(self, pid: int, select_present: bool) -> dict:
        if not select_present:
            return {"current": None, "select": None, "logs": []}
        return {
            "current": {
                "round": 1 + sum(self.wins),
                "players": [{"win": self.wins[0]}, {"win": self.wins[1]}],
            },
            "select": {"option": [{"type": 14}], "minCount": 1, "maxCount": 1},
            "logs": [],
        }

    def reset(self) -> list[dict]:
        self.submitted_decks = [None, None]
        self.step_idx = 0
        self.wins = [0, 0]
        self.done = False
        if self.simultaneous_deck_submit:
            return [
                {"status": "ACTIVE", "reward": 0.0, "observation": self._obs(0, False)},
                {"status": "ACTIVE", "reward": 0.0, "observation": self._obs(1, False)},
            ]
        return [
            {"status": "ACTIVE", "reward": 0.0, "observation": self._obs(0, False)},
            {"status": "INACTIVE", "reward": 0.0, "observation": self._obs(1, False)},
        ]

    def _resolve_winner(self, actions: list[list[int]]) -> int:
        if self.winner_rule == "p0_always":
            return 0
        if self.winner_rule == "marker":
            m0 = actions[0][0] if actions[0] else 0
            m1 = actions[1][0] if actions[1] else 0
            if m0 != m1:
                return 0 if m0 > m1 else 1
        d0 = self.submitted_decks[0] or [0]
        d1 = self.submitted_decks[1] or [0]
        if d0[0] != d1[0]:
            return 0 if d0[0] > d1[0] else 1
        return 0

    def step(self, actions: list[list[int]]) -> list[dict]:
        for pid in (0, 1):
            if self.submitted_decks[pid] is None and len(actions[pid]) == 60:
                self.submitted_decks[pid] = list(actions[pid])

        if self.submitted_decks[0] is None or self.submitted_decks[1] is None:
            return [
                {
                    "status": "ACTIVE" if self.submitted_decks[0] is None else "INACTIVE",
                    "reward": 0.0,
                    "observation": self._obs(0, False),
                },
                {
                    "status": "ACTIVE" if self.submitted_decks[1] is None else "INACTIVE",
                    "reward": 0.0,
                    "observation": self._obs(1, False),
                },
            ]

        self.step_idx += 1
        if self.step_idx >= self.decision_steps:
            winner = self._resolve_winner(actions)
            self.wins[winner] = 2
            self.done = True
            r0, r1 = (1.0, -1.0) if winner == 0 else (-1.0, 1.0)
            return [
                {"status": "DONE", "reward": r0, "observation": self._obs(0, True)},
                {"status": "DONE", "reward": r1, "observation": self._obs(1, True)},
            ]

        active_pid = (self.step_idx - 1) % 2
        return [
            {
                "status": "ACTIVE" if active_pid == 0 else "INACTIVE",
                "reward": 0.0,
                "observation": self._obs(0, True),
            },
            {
                "status": "ACTIVE" if active_pid == 1 else "INACTIVE",
                "reward": 0.0,
                "observation": self._obs(1, True),
            },
        ]


class TestEvalArena(unittest.TestCase):
    def test_wilson_ci_and_elo_diff(self) -> None:
        self.assertEqual(wilson_ci(0.0, 0), (0.0, 0.0))
        lo, hi = wilson_ci(50.0, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)
        self.assertIsNone(elo_diff(0.0))
        self.assertIsNone(elo_diff(1.0))
        half_elo = elo_diff(0.5)
        self.assertIsNotNone(half_elo)
        assert half_elo is not None
        self.assertAlmostEqual(half_elo, 0.0, places=6)
        elo_75 = elo_diff(0.75)
        self.assertIsNotNone(elo_75)
        assert elo_75 is not None
        self.assertGreater(elo_75, 150.0)

    def test_play_bo3_match_simultaneous_and_sequential_submit(self) -> None:
        a0 = _DummyAgent(marker=5)
        a1 = _DummyAgent(marker=2)
        d0 = [100] * 60
        d1 = [50] * 60

        for sim in (True, False):
            captured: list[_MockArenaCabtEnv] = []

            def _factory(s: bool = sim) -> _MockArenaCabtEnv:
                env = _MockArenaCabtEnv(winner_rule="first_card_id", simultaneous_deck_submit=s)
                captured.append(env)
                return env

            res = play_bo3_match(a0, a1, d0, d1, raw_env_factory=_factory)
            self.assertEqual(captured[0].submitted_decks, [d0, d1])
            self.assertEqual(res.match_winner, 0)
            self.assertEqual(res.round_wins, (2, 0))
            self.assertEqual(res.steps, (2, 1))
            self.assertEqual(len(res.latencies_ms[0]), 2)
            self.assertEqual(len(res.latencies_ms[1]), 1)
            self.assertIsNone(res.error)

    def test_run_matchup_side_swap_and_paired_mirror_pool(self) -> None:
        # Player 0 always wins -> A wins even matches (seat 0) and loses odd matches (seat 1)
        a_same = _DummyAgent(marker=1)
        b_same = _DummyAgent(marker=1)
        pool = [("d1.csv", [11] * 60), ("d2.csv", [22] * 60), ("d3.csv", [33] * 60)]
        summary = run_matchup(
            a_same,
            b_same,
            name_a="A",
            name_b="B",
            deck_pool=pool,
            mirror=True,
            n_matches=6,
            swap_sides=True,
            seed=123,
            raw_env_factory=lambda: _MockArenaCabtEnv(winner_rule="p0_always"),
            progress_every=0,
        )
        res = summary["results"]
        self.assertEqual(res["wins"], 3)
        self.assertEqual(res["losses"], 3)
        self.assertEqual(res["draws"], 0)
        self.assertAlmostEqual(res["winrate"], 0.5, places=6)
        self.assertAlmostEqual(res["p0_winrate"], 1.0, places=6)
        self.assertAlmostEqual(res["p1_winrate"], 0.0, places=6)

        matches = summary["matches"]
        # Paired matches (0,1), (2,3), (4,5) use the exact same mirrored deck
        for pair in range(3):
            m0, m1 = matches[2 * pair], matches[2 * pair + 1]
            self.assertEqual(m0["a_seat"], 0)
            self.assertEqual(m1["a_seat"], 1)
            self.assertEqual(m0["deck_a"], m0["deck_b"])
            self.assertEqual(m0["deck_a"], m1["deck_a"])

    def test_run_deck_tournament_ranks_candidates_against_meta_pool(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        pool_dir = repo_root / "decks/meta_pool"
        pool, probs = load_deck_pool(pool_dir, weighted=True)
        candidates = _resolve_candidate_decks(None, pool_dir, top_k_meta=3, include_default_deck=True)
        self.assertGreaterEqual(len(candidates), 4)

        # Pick decks with first card IDs strictly below pool min / mid / above pool max
        first_ids = sorted(d[0] for _, d in pool)
        mid_id = first_ids[len(first_ids) // 2]
        synth_cands = [
            ("weak.csv", [max(0, first_ids[0] - 1)] * 60),
            ("strong.csv", [9999] * 60),
            ("mid.csv", [mid_id] * 60),
        ]
        agent = _DummyAgent(marker=1)
        summary = run_deck_tournament(
            agent,
            agent,
            synth_cands,
            pool,
            opp_deck_probs=probs,
            matches_per_deck=6,
            seed=99,
            raw_env_factory=lambda: _MockArenaCabtEnv(winner_rule="first_card_id"),
            progress_every=0,
        )
        rankings = summary["rankings"]
        self.assertEqual(rankings[0]["deck"], "strong.csv")
        self.assertAlmostEqual(rankings[0]["winrate"], 1.0, places=6)
        self.assertEqual(rankings[-1]["deck"], "weak.csv")
        self.assertAlmostEqual(rankings[-1]["winrate"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
