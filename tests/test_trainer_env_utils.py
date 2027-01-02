"""Unit and end-to-end smoke tests for utils, logger, CabtEnv, BCTrainer, and PPOTrainer."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np

from ptcg.datasets.collate import BCCollator
from ptcg.datasets.dataset import BCDatasetConfig, ShardAwareBatchSampler, ShardDataset
from ptcg.datasets.parser import EncodedStep, ParserConfig, load_replay_file, parse_replay
from ptcg.env import CabtEnv, CabtEnvConfig, decode_action_to_cabt
from ptcg.logger import LocalJsonlLogger, build_logger
from ptcg.loss import BCLossConfig
from ptcg.model import (
    BaselineModelConfig,
    BaselinePolicyValueNet,
    PTCGFormer,
    PTCGFormerConfig,
)
from ptcg.trainer import (
    BCTrainer,
    BCTrainerConfig,
    PPOTrainer,
    PPOTrainerConfig,
    compute_gae,
    predict_encoded_step,
)
from ptcg.utils import (
    build_warmup_cosine_schedule,
    extract_inference_params,
    load_checkpoint,
    load_deck_csv,
    save_checkpoint,
    weight_decay_mask,
)
from tests.test_dataset_collate import _make_synthetic_shard


class _MockRawCabtEnv:
    """Minimal mock of `kaggle_environments` `cabt` simulation supporting BO3 rounds."""

    def __init__(self, decks: list[list[int]], max_steps: int = 8) -> None:
        self.decks = decks
        self.max_steps = max_steps
        self.step_count = 0
        self.round_num = 1
        self.wins = [0, 0]
        self.done = False

    def _make_player_state(self, pid: int, active: bool) -> dict:
        hand = [{"id": int(self.decks[pid][i]), "playerIndex": pid, "serial": i + 1} for i in range(4)]
        active_pkm = {
            "id": int(self.decks[pid][10]),
            "playerIndex": pid,
            "serial": 11,
            "hp": 100,
            "maxHp": 120,
            "appearThisTurn": 0,
            "energies": [0],
            "energyCards": [{"id": int(self.decks[pid][20]), "playerIndex": pid, "serial": 21}],
            "preEvolution": [],
            "tools": [],
        }
        return {
            "active": [active_pkm],
            "bench": [],
            "hand": hand,
            "handCount": len(hand),
            "deckCount": 50,
            "discard": [],
            "prize": [None] * 6,
            "win": self.wins[pid],
            "asleep": 0,
            "burned": 0,
            "confused": 0,
            "paralyzed": 0,
            "poisoned": 0,
            "benchMax": 5,
        }

    def _obs_for(self, pid: int) -> dict:
        p0 = self._make_player_state(0, pid == 0)
        p1 = self._make_player_state(1, pid == 1)
        return {
            "current": {
                "round": self.round_num,
                "turn": self.step_count + 1,
                "turnActionCount": 1,
                "firstPlayer": 0,
                "yourIndex": pid,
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
                "option": [
                    {"type": 7, "index": 0},
                    {"type": 13, "attackId": 42},
                    {"type": 14},
                ],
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

    def _state(self) -> list[dict]:
        if self.done:
            return [
                {"status": "DONE", "reward": 1.0, "observation": self._obs_for(0)},
                {"status": "DONE", "reward": -1.0, "observation": self._obs_for(1)},
            ]
        active_pid = self.step_count % 2
        return [
            {
                "status": "ACTIVE" if active_pid == 0 else "INACTIVE",
                "reward": 0.0,
                "observation": self._obs_for(0),
            },
            {
                "status": "ACTIVE" if active_pid == 1 else "INACTIVE",
                "reward": 0.0,
                "observation": self._obs_for(1),
            },
        ]

    def reset(self) -> list[dict]:
        self.step_count = 0
        self.round_num = 1
        self.wins = [0, 0]
        self.done = False
        return self._state()

    def step(self, actions: list[list[int]]) -> list[dict]:
        self.step_count += 1
        if self.step_count == self.max_steps // 2:
            self.round_num = 2
            self.wins = [1, 0]
        elif self.step_count >= self.max_steps:
            self.wins = [2, 0]
            self.done = True
        return self._state()


class TestTrainerEnvLoggerUtils(unittest.TestCase):
    def setUp(self) -> None:
        self.decks = [[10 + (i % 15) for i in range(60)], [30 + (i % 15) for i in range(60)]]

    def test_utils_checkpoint_and_logger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deck_path = root / "deck.csv"
            deck_path.write_text("\n".join(str(x) for x in self.decks[0]), encoding="utf-8")
            loaded_deck = load_deck_csv(deck_path)
            self.assertEqual(loaded_deck, self.decks[0])

            bad_deck = root / "bad_deck.csv"
            bad_deck.write_text("1\n2\n3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_deck_csv(bad_deck)

            sched = build_warmup_cosine_schedule(3e-4, total_steps=4, warmup_steps=50)
            self.assertIsNotNone(sched)

            # Checkpoint roundtrip + extract_inference_params
            params = {
                "shared_vocab": {"w": jax.numpy.ones((4, 4))},
                "belief_head": {"w": jax.numpy.ones((2, 2))},
                "priv_critic": {"w": jax.numpy.ones((2, 2))},
            }
            mask = weight_decay_mask(
                {"kernel": jax.numpy.ones((4, 4)), "bias": jax.numpy.zeros((4,))}
            )
            self.assertTrue(bool(mask["kernel"]))
            self.assertFalse(bool(mask["bias"]))

            inf_params = extract_inference_params(params)
            self.assertEqual(list(inf_params.keys()), ["shared_vocab"])

            ckpt_dir = root / "ckpt"
            save_checkpoint(ckpt_dir, params, config={"lr": 1e-4}, metrics={"top1": 0.9})
            restored, cfg, met = load_checkpoint(ckpt_dir, params)
            self.assertEqual(cfg["lr"], 1e-4)
            self.assertEqual(met["top1"], 0.9)
            np.testing.assert_allclose(restored["shared_vocab"]["w"], params["shared_vocab"]["w"])

            # Local logger
            log_dir = root / "logs"
            exp_logger = build_logger({"type": "local"}, output_dir=log_dir)
            self.assertIsInstance(exp_logger, LocalJsonlLogger)
            exp_logger.log_params({"seed": 67})
            exp_logger.log_metrics({"loss": 0.5}, step=1, prefix="train")
            exp_logger.close()
            self.assertTrue((log_dir / "run_params.json").exists())
            self.assertTrue((log_dir / "metrics.jsonl").exists())

    def test_cabt_env_and_decode_action(self) -> None:
        env = CabtEnv(
            CabtEnvConfig(max_options=16),
            raw_env_factory=lambda _cfg, decks: _MockRawCabtEnv(decks, max_steps=6),
        )
        out = env.reset(decks=self.decks)
        self.assertFalse(out.done)
        self.assertEqual(out.active_player, 0)
        self.assertIsNotNone(out.encoded_step)
        self.assertIsNotNone(out.privileged)
        assert out.encoded_step is not None
        assert out.privileged is not None
        self.assertEqual(out.privileged["opp_hand_ids"].shape, (24,))

        # Test decode_action_to_cabt: synthetic PASS_NONE -> []
        n_raw = out.encoded_step.option_feats.shape[0] - int(out.encoded_step.has_synthetic_pass)
        self.assertEqual(
            decode_action_to_cabt([n_raw, -1], [True, False], out.encoded_step),
            [],
        )
        self.assertEqual(
            decode_action_to_cabt([1, 0, 1], [True, True, True], out.encoded_step),
            [0, 1],
        )

        saw_round_done = False
        while not out.done:
            out = env.step([0])
            if out.round_done and not out.done:
                saw_round_done = True
                self.assertEqual(out.rewards, (1.0, -1.0))
        self.assertTrue(saw_round_done)
        self.assertTrue(out.done)
        self.assertEqual(out.rewards, (1.0, -1.0))

    def test_bc_trainer_for_baseline_and_ptcg_former(self) -> None:
        parser_cfg = ParserConfig()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_train = _make_synthetic_shard(
                root / "train/shard_000000.npz",
                parser_cfg,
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
            s_val = _make_synthetic_shard(
                root / "val/shard_000000.npz",
                parser_cfg,
                [
                    {
                        "n_opts": [4, 5, 4, 5],
                        "actions": [[1], [2], [0], [3]],
                        "round_reward": 1.0,
                        "match_reward": 1.0,
                        "min_score": 1300.0,
                        "avg_score": 1350.0,
                    }
                ],
            )
            metadata = {
                "manifest_path": "unused.csv",
                "seed": 0,
                "val_ratio": 0.2,
                "parser_config": asdict(parser_cfg),
                "splits": {
                    "train": {"shards": [s_train]},
                    "val": {"shards": [s_val]},
                },
            }
            (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

            train_ds = ShardDataset(BCDatasetConfig(data_dir=root, split="train", max_options=8))
            val_ds = ShardDataset(
                BCDatasetConfig(data_dir=root, split="val", max_options=8, skip_single_option=False)
            )
            train_sampler = ShardAwareBatchSampler(train_ds, batch_size=4, shuffle=True, drop_last=True, seed=0)
            val_sampler = ShardAwareBatchSampler(val_ds, batch_size=4, shuffle=False, drop_last=False, seed=0)
            train_collator = BCCollator(max_options=8)
            val_collator = BCCollator(max_options=8, pad_to_batch_size=4)

            # 1. Baseline BCTrainer
            base_out = root / "out_base"
            base_model = BaselinePolicyValueNet(BaselineModelConfig(d_model=32, zone_dim=16, trunk_layers=1))
            base_trainer = BCTrainer(
                model=base_model,
                loss_cfg=BCLossConfig(policy_loss_type="soft_ce"),
                trainer_cfg=BCTrainerConfig(
                    epochs=2,
                    lr=1e-3,
                    warmup_steps=1,
                    log_every_steps=1,
                    output_dir=str(base_out),
                ),
                train_dataset=train_ds,
                val_dataset=val_ds,
                train_sampler=train_sampler,
                val_sampler=val_sampler,
                train_collator=train_collator,
                val_collator=val_collator,
                exp_logger=LocalJsonlLogger(base_out),
            )
            base_summary = base_trainer.fit()
            self.assertEqual(base_summary["total_steps"], 4)
            self.assertTrue((base_out / "checkpoints/best/params").exists())
            self.assertTrue((base_out / "summary.json").exists())

            # 2. PTCGFormer BCTrainer with AR loss + predict_encoded_step
            former_out = root / "out_former"
            former_model = PTCGFormer(
                PTCGFormerConfig(d_model=32, num_layers=1, num_heads=4, d_ff=64, d_ff_option=64, num_option_layers=1)
            )
            former_trainer = BCTrainer(
                model=former_model,
                loss_cfg=BCLossConfig(policy_loss_type="ar_ce"),
                trainer_cfg=BCTrainerConfig(
                    epochs=2,
                    lr=1e-3,
                    warmup_steps=1,
                    log_every_steps=1,
                    output_dir=str(former_out),
                ),
                train_dataset=train_ds,
                val_dataset=val_ds,
                train_sampler=train_sampler,
                val_sampler=val_sampler,
                train_collator=train_collator,
                val_collator=val_collator,
                exp_logger=LocalJsonlLogger(former_out),
            )
            former_summary = former_trainer.fit()
            self.assertEqual(former_summary["total_steps"], 4)
            self.assertTrue(np.isfinite(former_summary["best_val_metrics"]["top1_acc"]))

            sample0 = train_ds[0]
            enc_step = EncodedStep(
                global_scalars=sample0["obs"]["global_scalars"],
                global_cats=sample0["obs"]["global_cats"],
                pkm_card_ids=sample0["obs"]["pkm_card_ids"],
                pkm_tool_ids=sample0["obs"]["pkm_tool_ids"],
                pkm_feats=sample0["obs"]["pkm_feats"],
                hand_card_ids=sample0["obs"]["hand_card_ids"],
                hand_len=int(sample0["obs"]["hand_lens"]),
                self_discard_ids=sample0["obs"]["self_discard_ids"],
                self_discard_len=int(sample0["obs"]["self_discard_lens"]),
                opp_discard_ids=sample0["obs"]["opp_discard_ids"],
                opp_discard_len=int(sample0["obs"]["opp_discard_lens"]),
                deck_card_ids=sample0["obs"]["deck_card_ids_seq"],
                deck_card_counts=sample0["obs"]["deck_card_counts"],
                opp_events=sample0["obs"]["opp_events"],
                opp_event_len=int(sample0["obs"]["opp_event_lens"]),
                opp_known_hand_ids=np.zeros(parser_cfg.max_opp_known_hand, dtype=np.int16),
                opp_known_hand_meta=np.zeros((parser_cfg.max_opp_known_hand, 2), dtype=np.float16),
                opp_known_hand_len=0,
                option_feats=sample0["option_feats"],
                min_count=int(sample0["obs"]["min_counts"]),
                max_count=int(sample0["obs"]["max_counts"]),
                has_synthetic_pass=False,
            )
            pred_act, win_p = predict_encoded_step(
                former_trainer.state.params, former_model, enc_step, max_options=8
            )
            self.assertIsInstance(pred_act, list)
            self.assertTrue(0.0 <= win_p <= 1.0)

    def test_compute_gae_and_ppo_trainer_smoke(self) -> None:
        adv, ret = compute_gae(
            rewards=np.array([0.0, 1.0, 0.0], dtype=np.float32),
            values=np.array([0.2, 0.4, -0.1], dtype=np.float32),
            dones=np.array([0.0, 1.0, 1.0], dtype=np.float32),
            gamma=0.9,
            gae_lambda=0.95,
        )
        # Step 1 done=1 resets bootstrapping to step 2!
        self.assertAlmostEqual(float(adv[1]), 1.0 - 0.4, places=5)
        self.assertAlmostEqual(float(adv[2]), 0.0 - (-0.1), places=5)
        np.testing.assert_allclose(ret, adv + np.array([0.2, 0.4, -0.1], dtype=np.float32), atol=1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ppo_out"
            env = CabtEnv(
                CabtEnvConfig(max_options=8),
                raw_env_factory=lambda _cfg, _decks: _MockRawCabtEnv(self.decks, max_steps=6),
            )
            # Pre-seed decks on env.reset via wrapper
            orig_reset = env.reset
            env.reset = lambda decks=None: orig_reset(decks=self.decks if decks is None else decks)  # type: ignore[method-assign]

            model = PTCGFormer(
                PTCGFormerConfig(
                    d_model=32,
                    num_layers=1,
                    num_heads=4,
                    d_ff=64,
                    d_ff_option=64,
                    num_option_layers=1,
                    num_priv_layers=1,
                    dropout_rate=0.1,
                )
            )
            ppo_cfg = PPOTrainerConfig(
                num_updates=2,
                steps_per_update=12,
                ppo_epochs=2,
                minibatch_size=6,
                max_options=8,
                league_snapshot_interval=1,
                save_interval_updates=2,
                output_dir=str(out_dir),
            )
            trainer = PPOTrainer(
                model=model,
                env=env,
                cfg=ppo_cfg,
                exp_logger=LocalJsonlLogger(out_dir),
            )
            # Run with bc_anchor_params == initial params to verify KL-to-BC path too
            trainer.bc_anchor_params = jax.tree_util.tree_map(lambda x: x, trainer.state.params)
            trainer._compile_fns()
            summary = trainer.fit()

            self.assertEqual(summary["num_updates"], 2)
            self.assertTrue(np.isfinite(summary["last_metrics"]["total_loss"]))
            self.assertTrue((out_dir / "checkpoints/last/params").exists())
            self.assertTrue((out_dir / "summary.json").exists())

    def test_ppo_reset_value_heads_and_critic_warmup(self) -> None:
        from ptcg.datasets.collate import collate_encoded_steps
        from ptcg.utils.helpers import to_jax_tree

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ppo_warmup"
            env = CabtEnv(
                CabtEnvConfig(max_options=8),
                raw_env_factory=lambda _cfg, _decks: _MockRawCabtEnv(self.decks, max_steps=6),
            )
            orig_reset = env.reset
            env.reset = lambda decks=None: orig_reset(decks=self.decks if decks is None else decks)  # type: ignore[method-assign]

            model = PTCGFormer(
                PTCGFormerConfig(
                    d_model=32,
                    num_layers=1,
                    num_heads=4,
                    d_ff=64,
                    d_ff_option=64,
                    num_option_layers=1,
                    num_priv_layers=1,
                    dropout_rate=0.1,
                )
            )
            step0 = env.reset()
            assert step0.encoded_step is not None
            assert step0.privileged is not None
            dummy = to_jax_tree(collate_encoded_steps([step0.encoded_step], max_options=8))
            priv_arg = jax.tree_util.tree_map(lambda x: jax.numpy.asarray(x)[None, ...], step0.privileged)
            bc_params = model.init(
                jax.random.PRNGKey(0),
                dummy["obs"],
                dummy["options"],
                action_targets={
                    "action_indices": jax.numpy.zeros((1, 4), dtype=jax.numpy.int32),
                    "action_lens": jax.numpy.ones((1,), dtype=jax.numpy.int32),
                },
                privileged=priv_arg,
                deterministic=True,
                run_training_heads=True,
            )["params"]

            backup_dir = Path(tmp) / "ppo_backup"
            ppo_cfg = PPOTrainerConfig(
                num_updates=1,
                steps_per_update=12,
                ppo_epochs=2,
                minibatch_size=6,
                max_options=8,
                league_snapshot_interval=1,
                save_interval_updates=1,
                output_dir=str(out_dir),
                backup_dir=str(backup_dir),
                reset_value_heads=True,
                critic_warmup_updates=1,
                seed=123,
            )
            trainer = PPOTrainer(
                model=model,
                env=env,
                cfg=ppo_cfg,
                exp_logger=LocalJsonlLogger(out_dir),
                init_params=bc_params,
            )

            # 1. reset_value_heads replaced obs_value_head & priv_critic while preserving policy/backbone
            obs_val_diffs = [
                float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                for a, b in zip(
                    jax.tree_util.tree_leaves(trainer.state.params["obs_value_head"]),
                    jax.tree_util.tree_leaves(bc_params["obs_value_head"]),
                )
            ]
            priv_diffs = [
                float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                for a, b in zip(
                    jax.tree_util.tree_leaves(trainer.state.params["priv_critic"]),
                    jax.tree_util.tree_leaves(bc_params["priv_critic"]),
                )
            ]
            self.assertGreater(max(obs_val_diffs), 0.0)
            self.assertGreater(max(priv_diffs), 0.0)
            for a, b in zip(
                jax.tree_util.tree_leaves(trainer.state.params["ent_block_0"]),
                jax.tree_util.tree_leaves(bc_params["ent_block_0"]),
            ):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            for a, b in zip(
                jax.tree_util.tree_leaves(trainer.state.params["ar_decoder"]),
                jax.tree_util.tree_leaves(bc_params["ar_decoder"]),
            ):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

            pre_obs_val = jax.tree_util.tree_map(np.asarray, trainer.state.params["obs_value_head"])
            pre_priv = jax.tree_util.tree_map(np.asarray, trainer.state.params["priv_critic"])

            # 2. Warmup update updates critics, freezes backbone/policy bit-for-bit, skips league add
            summary = trainer.fit()
            self.assertLess(abs(summary["last_metrics"]["approx_kl"]), 1e-5)
            self.assertEqual(summary["last_metrics"]["clip_frac"], 0.0)
            for a, b in zip(
                jax.tree_util.tree_leaves(trainer.state.params["ent_block_0"]),
                jax.tree_util.tree_leaves(bc_params["ent_block_0"]),
            ):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            for a, b in zip(
                jax.tree_util.tree_leaves(trainer.state.params["ar_decoder"]),
                jax.tree_util.tree_leaves(bc_params["ar_decoder"]),
            ):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

            post_obs_diffs = [
                float(np.max(np.abs(np.asarray(a) - b)))
                for a, b in zip(
                    jax.tree_util.tree_leaves(trainer.state.params["obs_value_head"]),
                    jax.tree_util.tree_leaves(pre_obs_val),
                )
            ]
            post_priv_diffs = [
                float(np.max(np.abs(np.asarray(a) - b)))
                for a, b in zip(
                    jax.tree_util.tree_leaves(trainer.state.params["priv_critic"]),
                    jax.tree_util.tree_leaves(pre_priv),
                )
            ]
            self.assertGreater(max(post_obs_diffs), 0.0)
            self.assertGreater(max(post_priv_diffs), 0.0)
            self.assertEqual(len(trainer.league), 1)
            self.assertTrue((backup_dir / "checkpoints/last/params.npz").exists())
            self.assertTrue((backup_dir / "checkpoints/last/tree_paths.json").exists())
            self.assertTrue((backup_dir / "summary.json").exists())
            restored_backup, _, _ = load_checkpoint(backup_dir / "checkpoints/last")
            self.assertIn("priv_critic", restored_backup)
            self.assertIn("obs_value_head", restored_backup)

    def test_ptcg_former_full_bc_with_privileged_and_known_hand(self) -> None:
        from scripts.parse_replays import save_shard

        raw_dir = Path(__file__).resolve().parents[1] / "data/raw/playground/daily/2026-12-10"
        replay_files = sorted(raw_dir.glob("*.json"))[:2]
        if not replay_files:
            self.skipTest(f"No replay files found in {raw_dir}")

        parser_cfg = ParserConfig(max_opp_events=24, max_opp_known_hand=8)
        buffered = []
        for path in replay_files:
            trajs = parse_replay(load_replay_file(path), parser_cfg)
            for t in trajs:
                buffered.append((t, {"avg_score": 1400.0, "min_score": 1300.0}))

        # Verify opp_known_hand and privileged opp_hand consistency on real replays
        max_kh = max(int(t.opp_known_hand_lens.max()) for t, _ in buffered)
        self.assertGreaterEqual(max_kh, 0)
        for t, _ in buffered:
            self.assertEqual(t.opp_known_hand_ids.shape[1], 8)
            self.assertEqual(t.priv_opp_hand_ids.shape[1], parser_cfg.max_hand)
            for step_i in range(len(t.rewards)):
                opp_hc = round(float(t.global_scalars[step_i, 13]) * 20.0)
                kh_len = int(t.opp_known_hand_lens[step_i])
                ph_len = int(t.priv_opp_hand_lens[step_i])
                if kh_len > 0 and ph_len == opp_hc:
                    known_cards = set(int(c) for c in t.opp_known_hand_ids[step_i, :kh_len] if c > 0)
                    true_cards = set(int(c) for c in t.priv_opp_hand_ids[step_i, :ph_len] if c > 0)
                    self.assertTrue(known_cards.issubset(true_cards))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            half = max(1, len(buffered) // 2)
            s_tr = save_shard(buffered[:half], root / "train/shard_000000.npz", compress=False)
            s_va = save_shard(buffered[half:], root / "val/shard_000000.npz", compress=False)
            metadata = {
                "manifest_path": "real_test.csv",
                "seed": 0,
                "val_ratio": 0.5,
                "parser_config": asdict(parser_cfg),
                "splits": {"train": {"shards": [s_tr]}, "val": {"shards": [s_va]}},
            }
            (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

            tr_ds = ShardDataset(BCDatasetConfig(data_dir=root, split="train", max_options=64))
            va_ds = ShardDataset(
                BCDatasetConfig(data_dir=root, split="val", max_options=64, skip_single_option=False)
            )
            tr_smp = ShardAwareBatchSampler(tr_ds, batch_size=8, shuffle=True, drop_last=True, seed=1)
            va_smp = ShardAwareBatchSampler(va_ds, batch_size=8, shuffle=False, drop_last=False, seed=1)
            col_tr = BCCollator(max_options=64, belief_vocab_size=2048)
            col_va = BCCollator(max_options=64, pad_to_batch_size=8, belief_vocab_size=2048)

            out_dir = root / "full_former_bc"
            model = PTCGFormer(
                PTCGFormerConfig(
                    d_model=32,
                    num_layers=1,
                    num_heads=4,
                    d_ff=64,
                    d_ff_option=64,
                    num_option_layers=1,
                    num_priv_layers=1,
                    dropout_rate=0.1,
                )
            )
            trainer = BCTrainer(
                model=model,
                loss_cfg=BCLossConfig(
                    policy_loss_type="ar_ce",
                    value_loss_weight=0.5,
                    priv_value_loss_weight=0.5,
                    belief_loss_weight=0.2,
                ),
                trainer_cfg=BCTrainerConfig(
                    epochs=1,
                    max_steps_per_epoch=3,
                    max_val_steps=2,
                    lr=1e-3,
                    warmup_steps=1,
                    log_every_steps=1,
                    output_dir=str(out_dir),
                    run_training_heads=True,
                ),
                train_dataset=tr_ds,
                val_dataset=va_ds,
                train_sampler=tr_smp,
                val_sampler=va_smp,
                train_collator=col_tr,
                val_collator=col_va,
                exp_logger=LocalJsonlLogger(out_dir),
            )
            summary = trainer.fit()
            self.assertGreater(summary["last_train_metrics"]["priv_value_loss"], 0.0)
            self.assertGreater(summary["last_train_metrics"]["belief_loss"], 0.0)
            self.assertTrue(np.isfinite(summary["best_val_metrics"]["top1_acc"]))

    def test_cabt_env_opponent_deck_pool_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self_deck = [10 + (i % 12) for i in range(60)]
            self_path = root / "self_deck.csv"
            self_path.write_text("\n".join(str(x) for x in self_deck) + "\n", encoding="utf-8")

            pool_dir = root / "opp_pool"
            pool_dir.mkdir()
            opp_decks = {
                "meta_a.csv": [100 + (i % 10) for i in range(60)],
                "meta_b.csv": [200 + (i % 10) for i in range(60)],
                "meta_c.csv": [300 + (i % 10) for i in range(60)],
            }
            for name, deck in opp_decks.items():
                (pool_dir / name).write_text("\n".join(str(x) for x in deck) + "\n", encoding="utf-8")
            (pool_dir / "manifest.json").write_text(
                json.dumps(
                    [
                        {"file": "meta_a.csv", "count": 100},
                        {"file": "meta_b.csv", "count": 50},
                        {"file": "meta_c.csv", "count": 10},
                    ]
                ),
                encoding="utf-8",
            )

            seen_resets: list[tuple[list[int], list[int]]] = []

            def _capture_factory(_cfg: CabtEnvConfig, decks: list[list[int]]) -> _MockRawCabtEnv:
                seen_resets.append((list(decks[0]), list(decks[1])))
                return _MockRawCabtEnv(decks, max_steps=4)

            env_weighted = CabtEnv(
                CabtEnvConfig(
                    max_options=16,
                    self_deck_path=str(self_path),
                    opp_deck_pool_dir=str(pool_dir),
                    opp_deck_weighted=True,
                    seed=42,
                ),
                raw_env_factory=_capture_factory,
            )
            opp_names: set[str] = set()
            valid_opp_decks = list(opp_decks.values())
            for _ in range(20):
                out = env_weighted.reset()
                self.assertIn("opp_deck", out.info)
                opp_names.add(str(out.info["opp_deck"]))
                d0, d1 = seen_resets[-1]
                self.assertEqual(d0, self_deck)
                self.assertIn(d1, valid_opp_decks)
            self.assertGreaterEqual(len(opp_names), 2)

            # Uniform sampling (opp_deck_weighted=False)
            seen_uniform: list[str] = []
            env_uniform = CabtEnv(
                CabtEnvConfig(
                    max_options=16,
                    self_deck_path=str(self_path),
                    opp_deck_pool_dir=str(pool_dir),
                    opp_deck_weighted=False,
                    seed=7,
                ),
                raw_env_factory=lambda _cfg, decks: _MockRawCabtEnv(decks, max_steps=4),
            )
            for _ in range(15):
                out = env_uniform.reset()
                seen_uniform.append(str(out.info["opp_deck"]))
            self.assertGreaterEqual(len(set(seen_uniform)), 2)

        # Verify repository meta deck pool files on disk load cleanly
        repo_root = Path(__file__).resolve().parents[1]
        repo_default = load_deck_csv(repo_root / "decks/default_deck.csv")
        self.assertEqual(len(repo_default), 60)
        repo_pool_dir = repo_root / "decks/meta_pool"
        manifest = json.loads((repo_pool_dir / "manifest.json").read_text(encoding="utf-8"))
        csv_files = sorted(p.name for p in repo_pool_dir.glob("*.csv"))
        self.assertEqual([entry["file"] for entry in manifest], csv_files)
        self.assertGreaterEqual(len(csv_files), 10)
        for fname in csv_files:
            self.assertEqual(len(load_deck_csv(repo_pool_dir / fname)), 60)

    def test_cabt_env_zero_sum_terminal_reward_normalization(self) -> None:
        class _AsymmetricRewardEnv(_MockRawCabtEnv):
            def step(self, actions: list[list[int]]) -> list[dict]:
                self.step_count += 1
                self.done = True
                return [
                    {"status": "DONE", "reward": 1.0, "observation": self._obs_for(0)},
                    {"status": "DONE", "reward": 0.0, "observation": self._obs_for(1)},
                ]

        env = CabtEnv(
            CabtEnvConfig(max_options=8),
            raw_env_factory=lambda _cfg, decks: _AsymmetricRewardEnv(decks, max_steps=1),
        )
        env.reset(decks=self.decks)
        step_out = env.step([0])
        self.assertTrue(step_out.done)
        self.assertEqual(step_out.rewards, (1.0, -1.0))

    def test_ppo_partial_privileged_critic_training_and_detach_obs_value(self) -> None:
        from ptcg.datasets.collate import collate_encoded_steps
        from ptcg.trainer.ppo_trainer import LeagueOpponentPool
        from ptcg.utils.helpers import to_jax_tree

        class _Turn1NoPrivEnv(_MockRawCabtEnv):
            def reset(self) -> list[dict]:
                state = super().reset()
                # Simulate live cabt Turn 1 where inactive player has current=None -> privileged=None
                state[1]["observation"] = {"current": None, "select": None, "logs": []}
                return state

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ppo_partial_priv"
            env = CabtEnv(
                CabtEnvConfig(max_options=8),
                raw_env_factory=lambda _cfg, _decks: _Turn1NoPrivEnv(self.decks, max_steps=6),
            )
            orig_reset = env.reset
            env.reset = lambda decks=None: orig_reset(decks=self.decks if decks is None else decks)  # type: ignore[method-assign]

            model = PTCGFormer(
                PTCGFormerConfig(
                    d_model=32,
                    num_layers=1,
                    num_heads=4,
                    d_ff=64,
                    d_ff_option=64,
                    num_option_layers=1,
                    num_priv_layers=1,
                    stop_grad_obs_value=False,
                )
            )
            # Initialize dummy BC params using a step that has privileged features
            env.reset()
            step1 = env.step([0])
            assert step1.encoded_step is not None
            assert step1.privileged is not None
            dummy = to_jax_tree(collate_encoded_steps([step1.encoded_step], max_options=8))
            priv_arg = jax.tree_util.tree_map(lambda x: jax.numpy.asarray(x)[None, ...], step1.privileged)
            bc_params = model.init(
                jax.random.PRNGKey(0),
                dummy["obs"],
                dummy["options"],
                action_targets={
                    "action_indices": jax.numpy.zeros((1, 4), dtype=jax.numpy.int32),
                    "action_lens": jax.numpy.ones((1,), dtype=jax.numpy.int32),
                },
                privileged=priv_arg,
                deterministic=True,
                run_training_heads=True,
            )["params"]

            ppo_cfg = PPOTrainerConfig(
                num_updates=1,
                steps_per_update=12,
                ppo_epochs=2,
                minibatch_size=6,
                max_options=8,
                detach_obs_value=True,
                reset_value_heads=True,
                critic_warmup_updates=1,
                prize_shaping_coef=0.25,
                damage_shaping_coef=0.05,
                seed=77,
                output_dir=str(out_dir),
            )
            trainer = PPOTrainer(
                model=model,
                env=env,
                cfg=ppo_cfg,
                exp_logger=LocalJsonlLogger(out_dir),
                init_params=bc_params,
                bc_anchor_params=bc_params,
            )
            self.assertTrue(trainer.model.cfg.stop_grad_obs_value)

            pre_priv = jax.tree_util.tree_map(np.asarray, trainer.state.params["priv_critic"])
            summary = trainer.fit()

            # priv_valid_frac < 1.0 (turn 1 lacked priv), yet priv_value_loss > 0 and priv_critic updated!
            self.assertGreater(summary["last_metrics"]["priv_valid_frac"], 0.0)
            self.assertLess(summary["last_metrics"]["priv_valid_frac"], 1.0)
            self.assertGreater(summary["last_metrics"]["priv_value_loss"], 0.0)
            post_priv_diffs = [
                float(np.max(np.abs(np.asarray(a) - b)))
                for a, b in zip(
                    jax.tree_util.tree_leaves(trainer.state.params["priv_critic"]),
                    jax.tree_util.tree_leaves(pre_priv),
                )
            ]
            self.assertGreater(max(post_priv_diffs), 0.0)
            for a, b in zip(
                jax.tree_util.tree_leaves(trainer.state.params["ent_block_0"]),
                jax.tree_util.tree_leaves(bc_params["ent_block_0"]),
            ):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

            # LeagueOpponentPool retains anchor permanently even after > max_size snapshots
            anchor = {"w": jax.numpy.asarray([999.0])}
            pool = LeagueOpponentPool(max_size=2, anchor_params=anchor)
            for k in range(5):
                pool.add({"w": jax.numpy.asarray([float(k)])})
            self.assertEqual(len(pool), 3)
            rng_np = np.random.default_rng(0)
            sampled_vals = {float(pool.sample(rng_np, {"w": jax.numpy.asarray([-1.0])}, 0.0)["w"][0]) for _ in range(40)}
            self.assertIn(999.0, sampled_vals)

    def test_potential_based_reward_shaping_telescopes_and_rewards_ko(self) -> None:
        from ptcg.trainer.ppo_trainer import _PlayerStepRecord, compute_step_potential

        def _make_enc(self_prizes: int, opp_prizes: int, self_dmg: float = 0.0, opp_dmg: float = 0.0) -> EncodedStep:
            gs = np.zeros(27, dtype=np.float16)
            gs[10] = np.float16(self_prizes / 6.0)
            gs[15] = np.float16(opp_prizes / 6.0)
            pkm = np.zeros((18, 23), dtype=np.float16)
            pkm[0, 0] = np.float16(1.0)
            pkm[0, 5] = np.float16(self_dmg / 400.0)
            pkm[9, 0] = np.float16(1.0)
            pkm[9, 5] = np.float16(opp_dmg / 400.0)
            return EncodedStep(
                global_scalars=gs,
                global_cats=np.zeros(5, dtype=np.int16),
                pkm_card_ids=np.zeros(18, dtype=np.int16),
                pkm_tool_ids=np.zeros(18, dtype=np.int16),
                pkm_feats=pkm,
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
                option_feats=np.zeros((1, 11), dtype=np.int16),
                min_count=1,
                max_count=1,
                has_synthetic_pass=False,
            )

        s_even = _make_enc(6, 6)
        s_ko = _make_enc(4, 6)
        s_opp_ko = _make_enc(6, 4)

        self.assertAlmostEqual(compute_step_potential(s_even, 0.25, 0.05), 0.0, places=6)
        pot_ko = compute_step_potential(s_ko, 0.25, 0.05)
        self.assertAlmostEqual(pot_ko, 0.25 * (2.0 / 6.0), places=3)
        self.assertAlmostEqual(compute_step_potential(s_opp_ko, 0.25, 0.05), -pot_ko, places=5)

        # Verify telescoping property via PPOTrainer._flush_segment with gamma=1.0
        dummy_trainer = PPOTrainer.__new__(PPOTrainer)
        dummy_trainer.cfg = PPOTrainerConfig(
            gamma=1.0,
            gae_lambda=1.0,
            prize_shaping_coef=0.25,
            damage_shaping_coef=0.05,
        )
        records = [
            _PlayerStepRecord(
                obs={},
                options={},
                actions=np.zeros(4, dtype=np.int32),
                action_mask=np.zeros(4, dtype=bool),
                action_lens=1,
                log_prob=0.0,
                value=0.0,
                privileged=None,
                potential=compute_step_potential(s_even, 0.25, 0.05),
                reward=0.0,
                done=False,
            ),
            _PlayerStepRecord(
                obs={},
                options={},
                actions=np.zeros(4, dtype=np.int32),
                action_mask=np.zeros(4, dtype=bool),
                action_lens=1,
                log_prob=0.0,
                value=0.0,
                privileged=None,
                potential=pot_ko,
                reward=0.0,
                done=False,
            ),
            _PlayerStepRecord(
                obs={},
                options={},
                actions=np.zeros(4, dtype=np.int32),
                action_mask=np.zeros(4, dtype=bool),
                action_lens=1,
                log_prob=0.0,
                value=0.0,
                privileged=None,
                potential=pot_ko,
                reward=1.0,
                done=True,
            ),
        ]
        flat_r: list[_PlayerStepRecord] = []
        flat_adv: list[np.ndarray] = []
        flat_ret: list[np.ndarray] = []
        dummy_trainer._flush_segment(records, flat_r, flat_adv, flat_ret)

        # Step 0 has non-zero advantage thanks to immediate KO shaping, and returns stay in [-1, 1]
        self.assertAlmostEqual(float(flat_adv[0][0]), 1.0, places=5)
        self.assertAlmostEqual(float(flat_adv[0][1]), 1.0 - pot_ko, places=5)
        self.assertGreaterEqual(float(flat_ret[0].min()), -1.0)
        self.assertLessEqual(float(flat_ret[0].max()), 1.0)


if __name__ == "__main__":
    unittest.main()
