"""Tests for main.py Kaggle inference agent and conceptual bug-fix regressions."""

import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import main
from ptcg.datasets.collate import BCCollator
from ptcg.datasets.dataset import BCDatasetConfig, ShardAwareBatchSampler, ShardDataset
from ptcg.datasets.parser import (
    NUM_OPT_CATS,
    EncodedStep,
    OptionType,
    ParserConfig,
    load_replay_file,
    parse_replay,
)
from ptcg.env import CabtEnv, CabtEnvConfig, decode_action_to_cabt
from ptcg.logger import LocalJsonlLogger
from ptcg.loss import BCLossConfig, compute_bc_loss_and_metrics
from ptcg.loss.loss import _compute_ar_policy_loss
from ptcg.model import (
    BaselineModelConfig,
    BaselinePolicyValueNet,
    PTCGFormer,
    PTCGFormerConfig,
)
from ptcg.trainer import BCTrainer, BCTrainerConfig, PPOTrainer, PPOTrainerConfig
from ptcg.utils import extract_inference_params, load_checkpoint, save_checkpoint
from tests.test_dataset_collate import _make_synthetic_shard
from tests.test_models import _make_sample

RAW_REPLAY_DIR = Path(__file__).resolve().parents[1] / "data/raw/playground/daily/2026-12-10"


class _RealStep0MockRawEnv:
    """Mock raw cabt env matching real Kaggle step-0 deck submission & round-transition staleness."""

    def __init__(self, decks: list[list[int]]) -> None:
        self.expected_decks = decks
        self.submitted_decks: list[list[int]] = []
        self.step_count = 0
        self.done = False

    def _p_state(self, pid: int, win: int, card_id: int) -> dict[str, Any]:
        return {
            "active": [
                {
                    "id": card_id,
                    "playerIndex": pid,
                    "serial": 1,
                    "hp": 100,
                    "maxHp": 100,
                    "appearThisTurn": 0,
                    "energies": [],
                    "energyCards": [],
                    "preEvolution": [],
                    "tools": [],
                }
            ],
            "bench": [],
            "hand": [{"id": card_id + 1, "playerIndex": pid, "serial": 2}],
            "handCount": 1,
            "deckCount": 50,
            "discard": [],
            "prize": [None] * 6,
            "win": win,
            "asleep": 0,
            "burned": 0,
            "confused": 0,
            "paralyzed": 0,
            "poisoned": 0,
            "benchMax": 5,
        }

    def _obs(self, pid: int, rnd: int, win0: int, win1: int) -> dict[str, Any]:
        return {
            "current": {
                "round": rnd,
                "turn": self.step_count,
                "turnActionCount": 1,
                "firstPlayer": 0,
                "yourIndex": pid,
                "energyAttached": 0,
                "retreated": 0,
                "supporterPlayed": 0,
                "stadiumPlayed": 0,
                "stadium": [],
                "looking": None,
                "players": [
                    self._p_state(0, win0, 100 + rnd),
                    self._p_state(1, win1, 200 + rnd),
                ],
            },
            "select": {
                "type": 0,
                "context": 0,
                "option": [{"type": 7, "index": 0}, {"type": 14}],
                "minCount": 0,
                "maxCount": 1,
                "effect": None,
                "contextCard": None,
                "deck": None,
                "remainDamageCounter": 0,
                "remainEnergyCost": 0,
            },
            "logs": [],
        }

    def reset(self) -> list[dict[str, Any]]:
        self.step_count = 0
        self.done = False
        # Real Kaggle cabt step 0 has keys present with None values!
        return [
            {
                "status": "ACTIVE",
                "reward": 0,
                "observation": {"current": None, "select": None, "logs": []},
            },
            {
                "status": "ACTIVE",
                "reward": 0,
                "observation": {"current": None, "select": None, "logs": []},
            },
        ]

    def step(self, actions: list[list[int]]) -> list[dict[str, Any]]:
        self.step_count += 1
        if self.step_count == 1:
            self.submitted_decks = actions
            # Player 1 hasn't acted yet -> current is still None
            return [
                {"status": "ACTIVE", "reward": 0, "observation": self._obs(0, 1, 0, 0)},
                {"status": "INACTIVE", "reward": 0, "observation": {"current": None, "select": None, "logs": []}},
            ]
        if self.step_count == 2:
            # Round 2 begins for Player 1, while Player 0 still has stale Round 1 obs
            return [
                {"status": "INACTIVE", "reward": 0, "observation": self._obs(0, 1, 0, 0)},
                {"status": "ACTIVE", "reward": 0, "observation": self._obs(1, 2, 0, 1)},
            ]
        self.done = True
        return [
            {"status": "DONE", "reward": -1, "observation": self._obs(0, 2, 0, 2)},
            {"status": "DONE", "reward": 1, "observation": self._obs(1, 2, 0, 2)},
        ]


def _make_live_obs(
    turn: int = 1,
    rnd: int = 1,
    n_opts: int = 5,
    min_count: int = 0,
    max_count: int = 1,
    logs: list[dict[str, Any]] | None = None,
    remaining_time: float = 500.0,
) -> dict[str, Any]:
    opts = [{"type": 7, "index": i % 4} for i in range(max(0, n_opts - 1))]
    if n_opts > 0:
        opts.append({"type": 14})
    p0 = {
        "active": [
            {
                "id": 100,
                "playerIndex": 0,
                "serial": 1,
                "hp": 120,
                "maxHp": 120,
                "appearThisTurn": 0,
                "energies": [0],
                "energyCards": [{"id": 2, "playerIndex": 0, "serial": 2}],
                "preEvolution": [],
                "tools": [],
            }
        ],
        "bench": [],
        "hand": [{"id": int(main.DEFAULT_DECK[i]), "playerIndex": 0, "serial": 10 + i} for i in range(4)],
        "handCount": 4,
        "deckCount": 50,
        "discard": [],
        "prize": [None] * 6,
        "win": 0,
        "asleep": 0,
        "burned": 0,
        "confused": 0,
        "paralyzed": 0,
        "poisoned": 0,
        "benchMax": 5,
    }
    p1 = {
        "active": [
            {
                "id": 200,
                "playerIndex": 1,
                "serial": 50,
                "hp": 90,
                "maxHp": 120,
                "appearThisTurn": 0,
                "energies": [],
                "energyCards": [],
                "preEvolution": [],
                "tools": [],
            }
        ],
        "bench": [],
        "hand": None,
        "handCount": 5,
        "deckCount": 49,
        "discard": [],
        "prize": [None] * 6,
        "win": 0,
        "asleep": 0,
        "burned": 0,
        "confused": 0,
        "paralyzed": 0,
        "poisoned": 0,
        "benchMax": 5,
    }
    return {
        "current": {
            "round": rnd,
            "turn": turn,
            "turnActionCount": 1,
            "firstPlayer": 0,
            "yourIndex": 0,
            "energyAttached": 0,
            "retreated": 0,
            "supporterPlayed": 0,
            "stadiumPlayed": 0,
            "stadium": [],
            "looking": None,
            "players": [p0, p1],
        },
        "select": {
            "type": 0,
            "context": 0,
            "option": opts,
            "minCount": min_count,
            "maxCount": max_count,
            "effect": None,
            "contextCard": None,
            "deck": None,
            "remainDamageCounter": 0,
            "remainEnergyCost": 0,
        },
        "logs": logs or [],
        "remainingOverageTime": remaining_time,
    }


class TestMainAgentAndRegressions(unittest.TestCase):
    def setUp(self) -> None:
        self.decks = [list(main.DEFAULT_DECK), list(main.DEFAULT_DECK)]
        self.parser_cfg = ParserConfig()

    def tearDown(self) -> None:
        main._AGENT = None

    def test_main_agent_ptcg_former_and_baseline_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_train = _make_synthetic_shard(
                root / "train/shard_000000.npz",
                self.parser_cfg,
                [
                    {
                        "n_opts": [4, 5, 6, 4],
                        "actions": [[1], [0, 2], [3], [2]],
                        "round_reward": 1.0,
                        "match_reward": 1.0,
                        "min_score": 1300.0,
                        "avg_score": 1350.0,
                    },
                    {
                        "n_opts": [5, 4, 6, 5],
                        "actions": [[0], [1], [2, 4], [1]],
                        "round_reward": -1.0,
                        "match_reward": -1.0,
                        "min_score": 1250.0,
                        "avg_score": 1300.0,
                    },
                ],
            )
            metadata = {
                "manifest_path": "unused.csv",
                "seed": 0,
                "val_ratio": 0.0,
                "parser_config": asdict(self.parser_cfg),
                "splits": {"train": {"shards": [s_train]}, "val": {"shards": []}},
            }
            (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

            train_ds = ShardDataset(BCDatasetConfig(data_dir=root, split="train", max_options=8))
            train_smp = ShardAwareBatchSampler(train_ds, batch_size=4, shuffle=True, drop_last=True, seed=0)
            collator = BCCollator(max_options=8)

            # 1. PTCGFormer saved with run_training_heads=True -> PTCGAgent strips training heads
            former_dir = root / "out_former"
            former_cfg = PTCGFormerConfig(
                d_model=32, num_layers=1, num_heads=4, d_ff=64, d_ff_option=64, num_option_layers=1, num_priv_layers=1
            )
            former_model = PTCGFormer(former_cfg)
            former_full_cfg = {
                "model": {"name": "ptcg_former", **asdict(former_cfg)},
                "data": {"train_collator": {"shift_option_slots": True}},
            }
            trainer = BCTrainer(
                model=former_model,
                loss_cfg=BCLossConfig(policy_loss_type="ar_ce"),
                trainer_cfg=BCTrainerConfig(
                    epochs=1,
                    lr=1e-3,
                    warmup_steps=1,
                    output_dir=str(former_dir),
                    run_training_heads=True,
                ),
                train_dataset=train_ds,
                val_dataset=None,
                train_sampler=train_smp,
                val_sampler=None,
                train_collator=collator,
                val_collator=None,
                exp_logger=LocalJsonlLogger(former_dir),
                full_config=former_full_cfg,
            )
            trainer.fit()

            ckpt_last = former_dir / "checkpoints/last"
            ptcg_agent = main.PTCGAgent(checkpoint_dir=ckpt_last)
            self.assertNotIn("belief_head", ptcg_agent.params)
            self.assertNotIn("priv_critic", ptcg_agent.params)

            # Step-0 deck submission
            self.assertEqual(ptcg_agent.act({"current": None, "select": None, "logs": []}), list(main.DEFAULT_DECK))
            self.assertEqual(ptcg_agent.act(None), list(main.DEFAULT_DECK))

            # Forced 1-option step must still update RoundTracker from obs["logs"]
            forced_log = [{"playerIndex": 1, "type": 6, "cardId": 119, "fromArea": 1, "toArea": 2, "serial": 77}]
            self.assertEqual(ptcg_agent.act(_make_live_obs(turn=1, n_opts=1, min_count=1, max_count=1, logs=forced_log)), [0])
            self.assertIn(77, ptcg_agent._tracker._known_hand)

            # >64 options bucketing (70 options + synthetic pass -> bucket 96)
            self.assertEqual(main._bucket_options(70), 96)
            act_70 = ptcg_agent.act(_make_live_obs(turn=2, n_opts=70, min_count=1, max_count=2))
            self.assertTrue(1 <= len(act_70) <= 2)
            self.assertTrue(all(0 <= a < 70 for a in act_70))

            # Low remainingOverageTime triggers fast legal fallback
            self.assertEqual(
                ptcg_agent.act(_make_live_obs(turn=3, n_opts=5, min_count=2, max_count=3, remaining_time=1.0)),
                [0, 1],
            )

            # Module-level Kaggle entrypoint `main.agent`
            old_env = os.environ.get("PTCG_CHECKPOINT_DIR")
            try:
                os.environ["PTCG_CHECKPOINT_DIR"] = str(ckpt_last)
                main._AGENT = None
                self.assertEqual(main.agent({"current": None, "select": None, "logs": []}), list(main.DEFAULT_DECK))
                a_live = main.agent(_make_live_obs(turn=2, n_opts=6, min_count=1, max_count=1))
                self.assertEqual(len(a_live), 1)
                self.assertTrue(0 <= a_live[0] < 6)
            finally:
                main._AGENT = None
                if old_env is None:
                    os.environ.pop("PTCG_CHECKPOINT_DIR", None)
                else:
                    os.environ["PTCG_CHECKPOINT_DIR"] = old_env

            # 2. Legacy Baseline checkpoint WITHOUT "parser" in config.json (infer max_opp_events=16)
            base_cfg = BaselineModelConfig(d_model=32, zone_dim=16, trunk_layers=1)
            base_model = BaselinePolicyValueNet(base_cfg)
            legacy_sample = _make_sample(np.random.default_rng(0), ParserConfig(max_opp_events=16), 5, [1])
            legacy_batch = jax.tree_util.tree_map(jnp.asarray, BCCollator(max_options=8)([legacy_sample]))
            legacy_params = base_model.init(
                jax.random.PRNGKey(0), legacy_batch["obs"], legacy_batch["options"], deterministic=True
            )["params"]
            legacy_ckpt = root / "legacy_baseline_ckpt"
            save_checkpoint(
                legacy_ckpt,
                legacy_params,
                config={"model": {"name": "baseline", **asdict(base_cfg)}},
            )
            legacy_agent = main.PTCGAgent(checkpoint_dir=legacy_ckpt)
            self.assertEqual(legacy_agent.parser_cfg.max_opp_events, 16)
            self.assertEqual(legacy_agent.act(None), list(main.DEFAULT_DECK))
            act_base = legacy_agent.act(_make_live_obs(turn=2, n_opts=5, min_count=1, max_count=1))
            self.assertEqual(len(act_base), 1)
            self.assertTrue(0 <= act_base[0] < 5)

    def test_real_replay_dry_run_with_ptcg_agent(self) -> None:
        replay_files = sorted(RAW_REPLAY_DIR.glob("*.json"))[:1]
        if not replay_files:
            self.skipTest(f"No replay files found in {RAW_REPLAY_DIR}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = PTCGFormerConfig(
                d_model=32, num_layers=1, num_heads=4, d_ff=64, d_ff_option=64, num_option_layers=1
            )
            model = PTCGFormer(cfg)
            sample = _make_sample(np.random.default_rng(1), self.parser_cfg, 8, [0])
            batch = jax.tree_util.tree_map(jnp.asarray, BCCollator(max_options=16)([sample]))
            params = model.init(
                jax.random.PRNGKey(0),
                batch["obs"],
                batch["options"],
                action_targets=batch["targets"],
                deterministic=True,
                run_training_heads=False,
            )["params"]
            ckpt_dir = root / "ckpt"
            save_checkpoint(
                ckpt_dir,
                params,
                config={"model": {"name": "ptcg_former", **asdict(cfg)}, "parser": asdict(self.parser_cfg)},
            )
            inst = main.PTCGAgent(checkpoint_dir=ckpt_dir)
            main._dry_run_replay(inst, replay_path=replay_files[0], player_id=0, max_steps=15)

    def test_cabt_env_real_step0_and_round_staleness(self) -> None:
        env = CabtEnv(
            CabtEnvConfig(max_options=8),
            raw_env_factory=lambda _cfg, decks: _RealStep0MockRawEnv(decks),
        )
        out0 = env.reset(decks=self.decks)
        self.assertFalse(out0.done)
        self.assertEqual(out0.active_player, 0)
        # Step 1: opponent obs["current"] is None -> privileged must be None without crashing
        self.assertIsNone(out0.privileged)

        # Step 2: Round 2 for player 1 while player 0 has stale Round 1 obs -> privileged must be None
        out1 = env.step([0])
        self.assertFalse(out1.done)
        self.assertEqual(out1.active_player, 1)
        self.assertTrue(out1.round_done)
        self.assertIsNone(out1.privileged)

        out2 = env.step([0])
        self.assertTrue(out2.done)

    def test_parse_replay_round_boundary_privileged_not_leaked(self) -> None:
        replay_files = sorted(RAW_REPLAY_DIR.glob("*.json"))[:3]
        if not replay_files:
            self.skipTest(f"No replay files found in {RAW_REPLAY_DIR}")

        saw_cross_round_stale = 0
        for path in replay_files:
            replay = load_replay_file(path)
            steps = replay["steps"]
            raw_opp_obs: dict[tuple[int, int], list[dict[str, Any] | None]] = {}
            for t in range(1, len(steps) - 1):
                step = steps[t]
                pid = 0 if step[0]["status"] == "ACTIVE" else 1
                rnd = int(step[pid]["observation"]["current"]["round"])
                raw_opp_obs.setdefault((pid, rnd), []).append(step[1 - pid].get("observation"))

            trajs = parse_replay(replay, self.parser_cfg)
            for traj in trajs:
                opp_obs_seq = raw_opp_obs[(traj.player_id, traj.round_num)]
                self.assertEqual(len(traj.rewards), len(opp_obs_seq))
                for i, opp_obs in enumerate(opp_obs_seq):
                    opp_cur = opp_obs.get("current") if opp_obs is not None else None
                    ph = int(traj.priv_opp_hand_lens[i])
                    if opp_cur is None or opp_cur.get("round") != traj.round_num:
                        if opp_cur is not None and opp_cur.get("round") != traj.round_num:
                            saw_cross_round_stale += 1
                        self.assertEqual(ph, 0)
                    else:
                        opp_hand = opp_cur["players"][1 - traj.player_id].get("hand") or ()
                        self.assertEqual(ph, min(len(opp_hand), self.parser_cfg.max_hand))

        self.assertGreater(saw_cross_round_stale, 0)

    def test_ar_decoder_pass_none_masked_after_step0_and_logprob_match(self) -> None:
        cfg = PTCGFormerConfig(
            d_model=32, num_layers=1, num_heads=4, d_ff=64, d_ff_option=64, num_option_layers=1, dropout_rate=0.0
        )
        model = PTCGFormer(cfg)
        sample = _make_sample(np.random.default_rng(7), self.parser_cfg, 5, [1], min_count=0, max_count=2)
        # Set option 4 to synthetic PASS_NONE (opt_type=16)
        sample["option_feats"][4, 0] = OptionType.PASS_NONE
        batch = jax.tree_util.tree_map(jnp.asarray, BCCollator(max_options=8)([sample]))

        params = model.init(
            jax.random.PRNGKey(0),
            batch["obs"],
            batch["options"],
            action_targets=batch["targets"],
            deterministic=True,
            run_training_heads=False,
        )["params"]

        # Decode with multiple seeds and verify PASS_NONE (idx 4) never appears alongside another pick
        for seed in range(10):
            dec = model.apply(
                {"params": params},
                batch["obs"],
                batch["options"],
                rng=jax.random.PRNGKey(seed),
                deterministic=True,
                method=PTCGFormer.decode_actions,
            )
            acts = [int(dec["actions"][0, t]) for t in range(4) if bool(dec["action_mask"][0, t])]
            if 4 in acts:
                self.assertEqual(acts, [4])

            dec_targets = {
                "action_indices": dec["actions"],
                "action_lens": jnp.sum(dec["action_mask"].astype(jnp.int32), axis=-1),
            }
            tf_out = model.apply(
                {"params": params},
                batch["obs"],
                batch["options"],
                action_targets=dec_targets,
                deterministic=True,
                run_training_heads=False,
            )
            nll = _compute_ar_policy_loss(tf_out["ar_logits"], batch["obs"], batch["options"], dec_targets)
            np.testing.assert_allclose(-np.asarray(nll), np.asarray(dec["joint_log_prob"]), atol=1e-5)

            # Verify teacher_force masked PASS_NONE (idx 4) out at step t=1
            if acts and acts[0] != 4:
                self.assertLess(float(tf_out["ar_logits"][0, 1, 4]), -1e8)

    def test_decode_action_to_cabt_min_count_padding(self) -> None:
        enc_step = EncodedStep(
            global_scalars=np.zeros(27, dtype=np.float16),
            global_cats=np.zeros(5, dtype=np.int16),
            pkm_card_ids=np.zeros(18, dtype=np.int16),
            pkm_tool_ids=np.zeros(18, dtype=np.int16),
            pkm_feats=np.zeros((18, 23), dtype=np.float16),
            hand_card_ids=np.zeros(24, dtype=np.int16),
            hand_len=0,
            self_discard_ids=np.zeros(60, dtype=np.int16),
            self_discard_len=0,
            opp_discard_ids=np.zeros(60, dtype=np.int16),
            opp_discard_len=0,
            deck_card_ids=np.zeros(32, dtype=np.int16),
            deck_card_counts=np.zeros(32, dtype=np.float16),
            opp_events=np.zeros((24, 7), dtype=np.int16),
            opp_event_len=0,
            opp_known_hand_ids=np.zeros(8, dtype=np.int16),
            opp_known_hand_meta=np.zeros((8, 2), dtype=np.float16),
            opp_known_hand_len=0,
            option_feats=np.zeros((8, NUM_OPT_CATS), dtype=np.int16),
            min_count=6,
            max_count=6,
            has_synthetic_pass=False,
        )
        # Only 4 actions returned by max_action_len=4 decoder; must pad up to 6
        picked = decode_action_to_cabt([5, 2, 7, 0], [True, True, True, True], enc_step)
        self.assertEqual(len(picked), 6)
        self.assertEqual(picked, [0, 1, 2, 3, 5, 7])

    def test_mse_calibration_and_belief_mask_and_ppo_warmstart(self) -> None:
        # 1. Value calibration: 2*sigmoid(z) - 1 == 0 when z == 0, and belief_loss skips missing priv hand
        cfg = PTCGFormerConfig(
            d_model=32, num_layers=1, num_heads=4, d_ff=64, d_ff_option=64, num_option_layers=1, num_priv_layers=1
        )
        model = PTCGFormer(cfg)
        s0 = _make_sample(np.random.default_rng(2), self.parser_cfg, 4, [0], round_reward=1.0)
        s1 = _make_sample(np.random.default_rng(3), self.parser_cfg, 4, [1], round_reward=-1.0)
        # Make s0 have non-zero opp handCount (scalar[13] > 0) while opp_hand_multi_hot is all zero
        s0["obs"]["global_scalars"][13] = np.float16(0.25)
        batch = jax.tree_util.tree_map(jnp.asarray, BCCollator(max_options=8)([s0, s1]))

        priv = {
            "opp_hand_ids": jnp.zeros((2, 24), dtype=jnp.int32),
            "opp_hand_mask": jnp.zeros((2, 24), dtype=bool),
            "opp_deck_ids": jnp.zeros((2, 32), dtype=jnp.int32),
            "opp_deck_counts": jnp.zeros((2, 32), dtype=jnp.float32),
            "opp_deck_mask": jnp.zeros((2, 32), dtype=bool),
        }
        # Only row 1 has valid opp_hand_multi_hot; row 0 is missing privileged hand despite opp handCount > 0
        priv_targets = {
            "opp_hand_multi_hot": jnp.zeros((2, 2048), dtype=jnp.float32).at[1, 15].set(1.0)
        }
        outputs = {
            "raw_logits": jnp.zeros((2, 8), dtype=jnp.float32),
            "value_logit": jnp.zeros((2,), dtype=jnp.float32),
            "win_prob": jnp.full((2,), 0.5, dtype=jnp.float32),
            "priv_value_logit": jnp.zeros((2,), dtype=jnp.float32),
            "belief_card_logits": jnp.zeros((2, 2048), dtype=jnp.float32),
        }
        loss_cfg = BCLossConfig(policy_loss_type="soft_ce", value_loss_type="mse", belief_loss_weight=0.2)
        _, metrics = compute_bc_loss_and_metrics(outputs, batch, loss_cfg, privileged_targets=priv_targets)
        # Only 1 of 2 rows had valid belief target
        self.assertEqual(float(metrics["belief_weight_sum"]), 1.0)
        # With value_logit=0 -> 2*sigmoid(0)-1 = 0, MSE against +/-1 is exactly 1.0 per row -> sum = 2.0
        self.assertAlmostEqual(float(metrics["value_loss_sum"]), 2.0, places=5)

        # 2. PPOTrainer warm-start from inference-only params (missing belief_head & priv_critic)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            params = model.init(
                jax.random.PRNGKey(0),
                batch["obs"],
                batch["options"],
                action_targets=batch["targets"],
                privileged=priv,
                deterministic=True,
                run_training_heads=True,
            )["params"]
            ckpt_dir = root / "full_ckpt"
            save_checkpoint(ckpt_dir, params)
            inf_params, _, _ = load_checkpoint(ckpt_dir, inference_only=True)
            self.assertEqual(inf_params.keys(), extract_inference_params(params).keys())

            env = CabtEnv(
                CabtEnvConfig(max_options=8),
                raw_env_factory=lambda _cfg, decks: _RealStep0MockRawEnv(decks),
            )
            orig_reset = env.reset
            env.reset = lambda decks=None: orig_reset(decks=self.decks if decks is None else decks)  # type: ignore[method-assign]

            ppo_trainer = PPOTrainer(
                model=model,
                env=env,
                cfg=PPOTrainerConfig(
                    num_updates=1,
                    steps_per_update=2,
                    ppo_epochs=1,
                    minibatch_size=2,
                    max_options=8,
                    output_dir=str(root / "ppo_out"),
                ),
                exp_logger=LocalJsonlLogger(root / "ppo_out"),
                init_params=inf_params,
                bc_anchor_params=inf_params,
            )
            self.assertIn("belief_head", ppo_trainer.state.params)
            self.assertIn("priv_critic", ppo_trainer.state.params)
            summary = ppo_trainer.fit()
            self.assertEqual(summary["num_updates"], 1)
            self.assertTrue(np.isfinite(summary["last_metrics"]["total_loss"]))

    def test_main_exec_without_file_and_portable_checkpoint(self) -> None:
        import os

        from ptcg.utils import load_deck_csv, save_portable_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = PTCGFormer(
                PTCGFormerConfig(
                    d_model=32,
                    num_layers=1,
                    num_heads=4,
                    d_ff=64,
                    d_ff_option=64,
                    num_option_layers=1,
                    num_priv_layers=1,
                )
            )
            env = CabtEnv(
                CabtEnvConfig(max_options=8),
                raw_env_factory=lambda _cfg, decks: _RealStep0MockRawEnv(decks),
            )
            step0 = env.reset(decks=self.decks)
            assert step0.encoded_step is not None
            from ptcg.datasets.collate import collate_encoded_steps
            from ptcg.utils.helpers import to_jax_tree

            dummy = to_jax_tree(collate_encoded_steps([step0.encoded_step], max_options=8))
            priv = {
                "opp_hand_ids": jnp.zeros((1, 24), dtype=jnp.int32),
                "opp_hand_mask": jnp.zeros((1, 24), dtype=bool),
                "opp_deck_ids": jnp.zeros((1, 32), dtype=jnp.int32),
                "opp_deck_counts": jnp.zeros((1, 32), dtype=jnp.float32),
                "opp_deck_mask": jnp.zeros((1, 32), dtype=bool),
            }
            params = model.init(
                jax.random.PRNGKey(0),
                dummy["obs"],
                dummy["options"],
                action_targets={
                    "action_indices": jnp.zeros((1, 4), dtype=jnp.int32),
                    "action_lens": jnp.ones((1,), dtype=jnp.int32),
                },
                privileged=priv,
                deterministic=True,
                run_training_heads=True,
            )["params"]

            port_dir = root / "portable_ckpt"
            save_portable_checkpoint(
                port_dir,
                params,
                config={"model": {"name": "ptcg_former", "d_model": 32, "num_layers": 1, "num_heads": 4, "d_ff": 64, "d_ff_option": 64, "num_option_layers": 1, "num_priv_layers": 1}},
                inference_only=True,
            )
            self.assertTrue((port_dir / "params.npz").exists())
            self.assertTrue((port_dir / "tree_paths.json").exists())

            restored, _, _ = load_checkpoint(port_dir, inference_only=True)
            self.assertNotIn("belief_head", restored)
            self.assertNotIn("priv_critic", restored)

            repo_root = Path(__file__).resolve().parents[1]
            meta07_path = repo_root / "decks/meta_pool/meta_07.csv"
            expected_deck = load_deck_csv(meta07_path)

            prev_ckpt = os.environ.get("PTCG_CHECKPOINT_DIR")
            prev_deck = os.environ.get("PTCG_DECK_PATH")
            os.environ["PTCG_CHECKPOINT_DIR"] = str(port_dir)
            os.environ["PTCG_DECK_PATH"] = str(meta07_path)
            try:
                ns: dict = {}
                exec(compile((repo_root / "main.py").read_text(encoding="utf-8"), "main.py", "exec"), ns)
                self.assertNotIn("__file__", ns)
                deck_out = ns["agent"]({"current": None, "select": None, "step": 0})
                self.assertEqual(deck_out, expected_deck)
            finally:
                if prev_ckpt is None:
                    os.environ.pop("PTCG_CHECKPOINT_DIR", None)
                else:
                    os.environ["PTCG_CHECKPOINT_DIR"] = prev_ckpt
                if prev_deck is None:
                    os.environ.pop("PTCG_DECK_PATH", None)
                else:
                    os.environ["PTCG_DECK_PATH"] = prev_deck


if __name__ == "__main__":
    unittest.main()
