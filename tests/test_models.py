"""Unit and sanity tests for BaselinePolicyValueNet, PTCGFormer, and pure-JAX losses."""

import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ptcg.datasets.collate import BCCollator
from ptcg.datasets.parser import (
    NUM_EVENT_FIELDS,
    NUM_GLOBAL_SCALARS,
    NUM_OPT_CATS,
    ParserConfig,
    load_replay_file,
    parse_replay,
)
from ptcg.loss import (
    BCLossConfig,
    aggregate_metric_sums,
    compute_bc_loss_and_metrics,
)
from ptcg.model import (
    BaselineModelConfig,
    BaselinePolicyValueNet,
    PTCGFormer,
    PTCGFormerConfig,
    count_parameters,
    resolve_option_entity_indices,
)

RAW_REPLAY_DIR = Path(__file__).resolve().parents[1] / "data/raw/playground/daily/2026-12-10"


def _make_sample(
    rng: np.random.Generator,
    parser_cfg: ParserConfig,
    n_opts: int,
    actions: list[int],
    round_reward: float = 1.0,
    select_type: int = 0,
    min_count: int = 1,
    max_count: int | None = None,
) -> dict:
    n_slots = parser_cfg.n_pkm_slots
    pkm_dim = parser_cfg.pkm_feat_dim
    if max_count is None:
        max_count = max(1, len(actions))

    obs = {
        "global_scalars": rng.uniform(0.0, 1.0, size=NUM_GLOBAL_SCALARS).astype(np.float16),
        "global_cats": np.array([select_type, 2, 10, 20, 30], dtype=np.int16),
        "pkm_card_ids": np.zeros(n_slots, dtype=np.int16),
        "pkm_tool_ids": np.zeros(n_slots, dtype=np.int16),
        "pkm_feats": np.zeros((n_slots, pkm_dim), dtype=np.float16),
        "hand_card_ids": np.zeros(parser_cfg.max_hand, dtype=np.int16),
        "hand_lens": np.int8(3),
        "self_discard_ids": np.zeros(parser_cfg.max_discard, dtype=np.int16),
        "self_discard_lens": np.int8(2),
        "opp_discard_ids": np.zeros(parser_cfg.max_discard, dtype=np.int16),
        "opp_discard_lens": np.int8(1),
        "deck_card_ids_seq": np.zeros(parser_cfg.max_unique_deck, dtype=np.int16),
        "deck_card_counts": np.zeros(parser_cfg.max_unique_deck, dtype=np.float16),
        "opp_events": np.zeros((parser_cfg.max_opp_events, NUM_EVENT_FIELDS), dtype=np.int16),
        "opp_event_lens": np.int8(2),
        "min_counts": np.int8(min_count),
        "max_counts": np.int8(max_count),
    }
    obs["pkm_card_ids"][0] = 100
    obs["pkm_card_ids"][1] = 105
    obs["pkm_card_ids"][1 + parser_cfg.max_bench] = 200
    obs["pkm_feats"][0, 0] = 1.0
    obs["pkm_feats"][1, 0] = 1.0
    obs["pkm_feats"][1 + parser_cfg.max_bench, 0] = 1.0
    obs["hand_card_ids"][:3] = [11, 22, 33]
    obs["self_discard_ids"][:2] = [44, 55]
    obs["opp_discard_ids"][:1] = [66]
    obs["deck_card_ids_seq"][:3] = [77, 88, 99]
    obs["deck_card_counts"][:3] = np.array([1.0, 0.5, 0.25], dtype=np.float16)
    obs["opp_events"][:2, 0] = [2, 5]
    obs["opp_events"][:2, 1] = [120, 130]
    obs["opp_events"][0, 6] = -120

    opt_feats = np.zeros((n_opts, NUM_OPT_CATS), dtype=np.int16)
    for k in range(n_opts):
        opt_feats[k, 0] = 8 if k % 2 == 0 else 13  # ATTACH / ATTACK
        opt_feats[k, 1] = 1
        opt_feats[k, 2] = 2  # HAND
        opt_feats[k, 3] = k % 3
        opt_feats[k, 4] = 50 + k * 7
        opt_feats[k, 5] = 5 if k % 2 == 0 else 4  # BENCH / ACTIVE
        opt_feats[k, 6] = 0 if k % 2 == 0 else -1
        opt_feats[k, 7] = 105 if k % 2 == 0 else 100
        opt_feats[k, 8] = 25 + k
        opt_feats[k, 9] = k % 6
        opt_feats[k, 10] = k % 3

    act_arr = np.full(parser_cfg.max_action_len, -1, dtype=np.int16)
    act_arr[: len(actions)] = actions

    return {
        "obs": obs,
        "option_feats": opt_feats,
        "action_indices": act_arr,
        "action_lens": np.int8(len(actions)),
        "round_reward": np.float32(round_reward),
    }


def _make_privileged_batch(bsz: int) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    priv = {
        "opp_hand_ids": jnp.ones((bsz, 24), dtype=jnp.int32) * 15,
        "opp_hand_mask": jnp.arange(24)[None, :] < 5,
        "opp_deck_ids": jnp.ones((bsz, 32), dtype=jnp.int32) * 25,
        "opp_deck_counts": jnp.ones((bsz, 32), dtype=jnp.float32) * 0.5,
        "opp_deck_mask": jnp.arange(32)[None, :] < 10,
        "own_prize_ids": jnp.ones((bsz, 6), dtype=jnp.int32) * 35,
        "own_prize_mask": jnp.ones((bsz, 6), dtype=bool),
    }
    priv["opp_hand_mask"] = jnp.broadcast_to(priv["opp_hand_mask"], (bsz, 24))
    priv["opp_deck_mask"] = jnp.broadcast_to(priv["opp_deck_mask"], (bsz, 32))

    multi_hot = jnp.zeros((bsz, 2048), dtype=jnp.float32).at[:, 15].set(1.0)
    return priv, {"opp_hand_multi_hot": multi_hot}


def _to_jax(tree: object) -> object:
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x), tree)


class TestBaselineAndPTCGFormer(unittest.TestCase):
    def setUp(self) -> None:
        self.parser_cfg = ParserConfig()
        self.rng = np.random.default_rng(123)
        samples = [
            _make_sample(self.rng, self.parser_cfg, 5, [1], 1.0, select_type=0, min_count=1, max_count=1),
            _make_sample(self.rng, self.parser_cfg, 6, [0, 3], -1.0, select_type=1, min_count=1, max_count=3),
            _make_sample(self.rng, self.parser_cfg, 4, [2], 1.0, select_type=8, min_count=1, max_count=1),
        ]
        # Pad batch size 3 -> 4 to exercise padded tail NaN-safety on every test
        self.collator = BCCollator(max_options=8, pad_to_batch_size=4)
        self.batch = _to_jax(self.collator(samples))

    # ------------------------------------------------------------------
    # BaselinePolicyValueNet tests
    # ------------------------------------------------------------------
    def test_baseline_scorers_and_ablations(self) -> None:
        configs = [
            BaselineModelConfig(d_model=64, zone_dim=32, option_scorer="mlp"),
            BaselineModelConfig(d_model=64, zone_dim=32, option_scorer="dot"),
            BaselineModelConfig(d_model=64, zone_dim=32, option_scorer="attn_mlp"),
            BaselineModelConfig(d_model=64, zone_dim=32, use_board=False),
            BaselineModelConfig(d_model=64, zone_dim=32, use_hand=False),
            BaselineModelConfig(d_model=64, zone_dim=32, use_discards=False),
            BaselineModelConfig(d_model=64, zone_dim=32, use_deck_tracker=False),
            BaselineModelConfig(d_model=64, zone_dim=32, use_opp_events=False),
            BaselineModelConfig(d_model=64, zone_dim=32, share_card_embedding=False),
        ]
        key = jax.random.PRNGKey(0)
        for cfg in configs:
            model = BaselinePolicyValueNet(cfg=cfg)
            variables = model.init(key, self.batch["obs"], self.batch["options"], deterministic=True)
            self.assertGreater(count_parameters(variables["params"]), 0)
            out = model.apply(
                variables,
                self.batch["obs"],
                self.batch["options"],
                deterministic=False,
                rngs={"dropout": key},
            )
            self.assertEqual(out["raw_logits"].shape, (4, 8))
            self.assertEqual(out["value_logit"].shape, (4,))
            for v in out.values():
                self.assertTrue(bool(jnp.all(jnp.isfinite(v))))

    def test_baseline_nan_safety_and_overfit(self) -> None:
        cfg = BaselineModelConfig(d_model=64, zone_dim=32, trunk_layers=1, dropout_rate=0.0)
        model = BaselinePolicyValueNet(cfg=cfg)
        loss_cfg = BCLossConfig(policy_loss_type="soft_ce", value_loss_weight=0.5)
        params = model.init(
            jax.random.PRNGKey(0), self.batch["obs"], self.batch["options"], deterministic=True
        )["params"]

        def loss_fn(p: dict) -> tuple[jax.Array, dict]:
            out = model.apply({"params": p}, self.batch["obs"], self.batch["options"], deterministic=True)
            return compute_bc_loss_and_metrics(out, self.batch, loss_cfg)

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        self.assertTrue(bool(jnp.isfinite(loss)))
        for leaf in jax.tree_util.tree_leaves(grads):
            self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
        agg = aggregate_metric_sums({k: float(v) for k, v in metrics.items()})
        self.assertEqual(agg["n_steps"], 3.0)

        # Synthetic 2-sample overfit
        s0 = _make_sample(self.rng, self.parser_cfg, 6, [2], round_reward=1.0)
        s1 = _make_sample(self.rng, self.parser_cfg, 6, [0], round_reward=-1.0)
        s1["obs"]["global_scalars"][:] = -1.0
        s1["obs"]["global_cats"][0] = 1
        batch2 = _to_jax(BCCollator(max_options=8)([s0, s1]))
        tx = optax.adamw(learning_rate=5e-3)
        opt_state = tx.init(params)

        @jax.jit
        def step(p: dict, o: optax.OptState) -> tuple[dict, optax.OptState, jax.Array, dict]:
            def fn(cp: dict) -> tuple[jax.Array, dict]:
                out = model.apply({"params": cp}, batch2["obs"], batch2["options"], deterministic=True)
                return compute_bc_loss_and_metrics(out, batch2, loss_cfg)

            (loss_val, m), g = jax.value_and_grad(fn, has_aux=True)(p)
            upd, no = tx.update(g, o, p)
            return optax.apply_updates(p, upd), no, loss_val, m

        init_loss = None
        last_agg = {}
        for i in range(50):
            params, opt_state, loss_val, m = step(params, opt_state)
            if i == 0:
                init_loss = float(loss_val)
            last_agg = aggregate_metric_sums({k: float(v) for k, v in m.items()})
        assert init_loss is not None
        self.assertLess(last_agg["total_loss"], init_loss * 0.2)
        self.assertGreaterEqual(last_agg["top1_acc"], 0.95)

    # ------------------------------------------------------------------
    # PTCGFormer tests
    # ------------------------------------------------------------------
    def test_entity_index_mapping(self) -> None:
        # Shifted option_feats: is_self=1, src=HAND slot 2 (col=3 -> 1), dst=BENCH slot 0 (col=6 -> 0)
        opt_feats = jnp.array(
            [
                [[8, 1, 2, 3, 10, 5, 1, 20, 0, 0, 0]],   # src: HAND[2] -> 1+18+2=21; dst: SELF BENCH[0] -> 2
                [[13, 1, 4, 1, 10, 0, 0, 0, 50, 0, 0]],  # src: SELF ACTIVE -> 1; dst: invalid
            ],
            dtype=jnp.int32,
        )
        s_idx, s_val, d_idx, d_val = resolve_option_entity_indices(
            opt_feats, n_pkm_slots=18, max_hand=24, self_disc_idx=75, opp_disc_idx=76, shift_option_slots=True
        )
        self.assertEqual(s_idx.tolist(), [[21], [1]])
        self.assertEqual(s_val.tolist(), [[True], [True]])
        self.assertEqual(d_idx.tolist(), [[2], [0]])
        self.assertEqual(d_val.tolist(), [[True], [False]])

    def test_ptcg_former_param_budget_and_ablations(self) -> None:
        # Verify full Kaggle-sized PTCGFormer inference vs train param count
        full_cfg = PTCGFormerConfig()
        full_model = PTCGFormer(cfg=full_cfg)
        priv, _ = _make_privileged_batch(4)
        key = jax.random.PRNGKey(0)

        inf_vars = full_model.init(
            key,
            self.batch["obs"],
            self.batch["options"],
            action_targets=self.batch["targets"],
            deterministic=True,
            run_training_heads=False,
        )
        inf_params = count_parameters(inf_vars["params"])
        self.assertGreater(inf_params, 3_000_000)
        self.assertLess(inf_params, 9_000_000)

        train_vars = full_model.init(
            key,
            self.batch["obs"],
            self.batch["options"],
            action_targets=self.batch["targets"],
            privileged=priv,
            deterministic=True,
            run_training_heads=True,
        )
        train_params = count_parameters(train_vars["params"])
        self.assertGreater(train_params, inf_params)

        # Compact configs covering every ablation toggle
        ablation_cfgs = [
            PTCGFormerConfig(d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128),
            PTCGFormerConfig(d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, use_adaln_zero=False),
            PTCGFormerConfig(d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, use_rel_bias=False),
            PTCGFormerConfig(d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, use_dual_pointer=False),
            PTCGFormerConfig(d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, use_option_attn=False),
            PTCGFormerConfig(d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, use_ar_decoder=False),
            PTCGFormerConfig(d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, use_opp_known_hand=False),
            PTCGFormerConfig(d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, use_belief_head=False),
            PTCGFormerConfig(d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, use_priv_critic=False),
        ]
        for cfg in ablation_cfgs:
            m = PTCGFormer(cfg=cfg)
            v = m.init(
                key,
                self.batch["obs"],
                self.batch["options"],
                action_targets=self.batch["targets"],
                privileged=priv,
                deterministic=True,
                run_training_heads=True,
            )
            out = m.apply(
                v,
                self.batch["obs"],
                self.batch["options"],
                action_targets=self.batch["targets"],
                privileged=priv,
                deterministic=False,
                run_training_heads=True,
                rngs={"dropout": key},
            )
            for val in out.values():
                self.assertTrue(bool(jnp.all(jnp.isfinite(val))))

    def test_extended_109_tokens_gradient_isolation_and_belief_flow(self) -> None:
        cfg = PTCGFormerConfig(
            d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, num_priv_layers=1
        )
        model = PTCGFormer(cfg=cfg)

        # Extend batch obs with 24 opp_events + 8 opp_known_hand -> exact N_ent = 109
        ext_obs = dict(self.batch["obs"])
        ext_obs["opp_event_cats"] = jnp.zeros((4, 24, 6), dtype=jnp.int32)
        ext_obs["opp_event_values"] = jnp.zeros((4, 24), dtype=jnp.float32)
        ext_obs["opp_event_mask"] = jnp.arange(24)[None, :] < 3
        ext_obs["opp_event_mask"] = jnp.broadcast_to(ext_obs["opp_event_mask"], (4, 24))
        ext_obs["opp_known_hand_ids"] = jnp.ones((4, 8), dtype=jnp.int32) * 17
        ext_obs["opp_known_hand_mask"] = jnp.broadcast_to(jnp.arange(8)[None, :] < 2, (4, 8))
        ext_obs["opp_known_hand_meta"] = jnp.zeros((4, 8, 2), dtype=jnp.float32)

        priv, priv_targets = _make_privileged_batch(4)
        key = jax.random.PRNGKey(5)
        variables = model.init(
            key,
            ext_obs,
            self.batch["options"],
            action_targets=self.batch["targets"],
            privileged=priv,
            deterministic=True,
            run_training_heads=True,
        )
        params = variables["params"]

        # Check exact N_ent == 109 via tokenizer call
        tok_out = model.apply(
            variables,
            ext_obs,
            jnp.zeros((4, 64), dtype=jnp.float32),
            model.shared_vocab if False else None,  # smoke via full forward shape below
            method=lambda mod, o, *_: mod.tokenizer(o, jnp.zeros((4, 64)), mod.shared_vocab)["x_ent"].shape,
        )
        self.assertEqual(tok_out, (4, 109, 64))

        # 1. stop_gradient isolation: loss ONLY on priv_value_logit must produce ZERO gradients on backbone!
        def priv_only_loss(p: dict) -> jax.Array:
            out = model.apply(
                {"params": p},
                ext_obs,
                self.batch["options"],
                action_targets=self.batch["targets"],
                privileged=priv,
                deterministic=True,
                run_training_heads=True,
            )
            return jnp.mean((out["priv_win_prob"] - self.batch["targets"]["win_targets"]) ** 2)

        priv_grads = jax.grad(priv_only_loss)(params)
        backbone_grad_max = max(
            float(jnp.max(jnp.abs(leaf)))
            for leaf in jax.tree_util.tree_leaves(priv_grads["ent_block_0"])
        )
        priv_critic_grad_max = max(
            float(jnp.max(jnp.abs(leaf)))
            for leaf in jax.tree_util.tree_leaves(priv_grads["priv_critic"])
        )
        shared_vocab_grad_max = max(
            float(jnp.max(jnp.abs(leaf)))
            for leaf in jax.tree_util.tree_leaves(priv_grads["shared_vocab"])
        )
        self.assertEqual(backbone_grad_max, 0.0)
        self.assertEqual(shared_vocab_grad_max, 0.0)
        self.assertGreater(priv_critic_grad_max, 0.0)

        # 2. Belief head gradient flow: loss ONLY on belief_card_logits MUST update backbone!
        def belief_only_loss(p: dict) -> jax.Array:
            out = model.apply(
                {"params": p},
                ext_obs,
                self.batch["options"],
                action_targets=self.batch["targets"],
                privileged=priv,
                deterministic=True,
                run_training_heads=True,
            )
            return jnp.mean(
                optax.sigmoid_binary_cross_entropy(
                    out["belief_card_logits"], priv_targets["opp_hand_multi_hot"]
                )
            )

        belief_grads = jax.grad(belief_only_loss)(params)
        belief_backbone_grad_max = max(
            float(jnp.max(jnp.abs(leaf)))
            for leaf in jax.tree_util.tree_leaves(belief_grads["ent_block_0"])
        )
        self.assertGreater(belief_backbone_grad_max, 0.0)

        # 3. Full multi-task AR + Belief + Priv loss NaN-safety on padded tail batch
        ext_batch = {**self.batch, "obs": ext_obs}
        loss_cfg = BCLossConfig(
            policy_loss_type="ar_ce",
            value_loss_weight=0.5,
            priv_value_loss_weight=0.5,
            belief_loss_weight=0.2,
        )

        def full_loss(p: dict) -> tuple[jax.Array, dict]:
            out = model.apply(
                {"params": p},
                ext_obs,
                self.batch["options"],
                action_targets=self.batch["targets"],
                privileged=priv,
                deterministic=True,
                run_training_heads=True,
            )
            return compute_bc_loss_and_metrics(out, ext_batch, loss_cfg, privileged_targets=priv_targets)

        (l_val, metrics), grads = jax.value_and_grad(full_loss, has_aux=True)(params)
        self.assertTrue(bool(jnp.isfinite(l_val)))
        for leaf in jax.tree_util.tree_leaves(grads):
            self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
        self.assertGreater(float(metrics["priv_value_loss_sum"]), 0.0)
        self.assertGreater(float(metrics["belief_loss_sum"]), 0.0)

    def test_stop_grad_obs_value_belief_scale_and_value_smoothing(self) -> None:
        cfg = PTCGFormerConfig(
            d_model=64,
            num_layers=2,
            num_heads=4,
            d_ff=128,
            d_ff_option=128,
            num_priv_layers=1,
            stop_grad_obs_value=True,
        )
        model = PTCGFormer(cfg=cfg)
        priv, priv_targets = _make_privileged_batch(4)
        key = jax.random.PRNGKey(17)
        variables = model.init(
            key,
            self.batch["obs"],
            self.batch["options"],
            action_targets=self.batch["targets"],
            privileged=priv,
            deterministic=True,
            run_training_heads=True,
        )
        params = variables["params"]

        # 1. stop_grad_obs_value=True isolates ent_block_0 from obs_value_head
        def obs_val_only_loss(p: dict) -> jax.Array:
            out = model.apply(
                {"params": p},
                self.batch["obs"],
                self.batch["options"],
                action_targets=self.batch["targets"],
                privileged=priv,
                deterministic=True,
                run_training_heads=True,
            )
            return jnp.mean((out["win_prob"] - self.batch["targets"]["win_targets"]) ** 2)

        obs_val_grads = jax.grad(obs_val_only_loss)(params)
        obs_val_backbone_max = max(
            float(jnp.max(jnp.abs(leaf)))
            for leaf in jax.tree_util.tree_leaves(obs_val_grads["ent_block_0"])
        )
        self.assertEqual(obs_val_backbone_max, 0.0)

        # belief_head must STILL backprop into ent_block_0 even when stop_grad_obs_value=True
        def belief_only_loss(p: dict) -> jax.Array:
            out = model.apply(
                {"params": p},
                self.batch["obs"],
                self.batch["options"],
                action_targets=self.batch["targets"],
                privileged=priv,
                deterministic=True,
                run_training_heads=True,
            )
            return jnp.mean(
                optax.sigmoid_binary_cross_entropy(
                    out["belief_card_logits"], priv_targets["opp_hand_multi_hot"]
                )
            )

        belief_grads = jax.grad(belief_only_loss)(params)
        belief_backbone_max = max(
            float(jnp.max(jnp.abs(leaf)))
            for leaf in jax.tree_util.tree_leaves(belief_grads["ent_block_0"])
        )
        self.assertGreater(belief_backbone_max, 0.0)

        # 2. Sparse prior init (< -3.0) & per_card belief_loss scale vs mean
        out = model.apply(
            variables,
            self.batch["obs"],
            self.batch["options"],
            action_targets=self.batch["targets"],
            privileged=priv,
            deterministic=True,
            run_training_heads=True,
        )
        self.assertTrue(bool(jnp.all(out["belief_card_logits"] < -3.0)))

        loss_cfg_per_card = BCLossConfig(
            policy_loss_type="ar_ce",
            value_label_smoothing=0.0,
            belief_loss_weight=0.1,
            belief_loss_mode="per_card",
        )
        loss_cfg_mean = BCLossConfig(
            policy_loss_type="ar_ce",
            value_label_smoothing=0.0,
            belief_loss_weight=0.1,
            belief_loss_mode="mean",
        )
        _, m_per_card = compute_bc_loss_and_metrics(
            out, self.batch, loss_cfg_per_card, privileged_targets=priv_targets
        )
        _, m_mean = compute_bc_loss_and_metrics(
            out, self.batch, loss_cfg_mean, privileged_targets=priv_targets
        )
        agg_pc = aggregate_metric_sums({k: float(v) for k, v in m_per_card.items()})
        agg_mn = aggregate_metric_sums({k: float(v) for k, v in m_mean.items()})
        self.assertGreater(agg_pc["belief_loss"], 1.0)
        self.assertLess(agg_pc["belief_loss"], 25.0)
        self.assertGreater(agg_pc["belief_loss"], agg_mn["belief_loss"] * 100.0)

        # 3. value_label_smoothing alters value_loss while preserving raw value_brier & value_acc
        loss_cfg_smooth = BCLossConfig(
            policy_loss_type="ar_ce",
            value_label_smoothing=0.1,
            belief_loss_weight=0.1,
            belief_loss_mode="per_card",
        )
        _, m_smooth = compute_bc_loss_and_metrics(
            out, self.batch, loss_cfg_smooth, privileged_targets=priv_targets
        )
        agg_sm = aggregate_metric_sums({k: float(v) for k, v in m_smooth.items()})
        self.assertNotAlmostEqual(agg_sm["value_loss"], agg_pc["value_loss"], places=5)
        self.assertAlmostEqual(agg_sm["value_brier"], agg_pc["value_brier"], places=6)
        self.assertAlmostEqual(agg_sm["value_acc"], agg_pc["value_acc"], places=6)

    def test_autoregressive_decode_and_exact_logprob_consistency(self) -> None:
        cfg = PTCGFormerConfig(
            d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, dropout_rate=0.0
        )
        model = PTCGFormer(cfg=cfg)
        key = jax.random.PRNGKey(11)
        variables = model.init(
            key,
            self.batch["obs"],
            self.batch["options"],
            action_targets=self.batch["targets"],
            deterministic=True,
            run_training_heads=False,
        )

        # Stochastic decode + exact joint log-prob check against teacher_force
        dec = model.apply(
            variables,
            self.batch["obs"],
            self.batch["options"],
            rng=jax.random.PRNGKey(99),
            deterministic=True,
            method=PTCGFormer.decode_actions,
        )
        actions = dec["actions"]         # [4, 4]
        act_mask = dec["action_mask"]    # [4, 4]
        self.assertEqual(actions.shape, (4, 4))
        self.assertTrue(bool(jnp.all(jnp.isfinite(dec["joint_log_prob"]))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(dec["joint_entropy"]))))
        # Padded tail row (idx 3) has all-False option_mask -> joint_log_prob == 0.0
        self.assertEqual(float(dec["joint_log_prob"][3]), 0.0)

        # Check no duplicate actions and legal bounds on active rows
        for b in range(3):
            picked = [int(actions[b, t]) for t in range(4) if bool(act_mask[b, t])]
            n_opt = int(self.batch["options"]["n_options"][b])
            self.assertEqual(len(picked), len(set(picked)))
            self.assertTrue(all(0 <= a < n_opt for a in picked))
            self.assertGreaterEqual(len(picked), int(self.batch["obs"]["min_counts"][b]))
            self.assertLessEqual(len(picked), int(self.batch["obs"]["max_counts"][b]))

        # Feed decoded actions into teacher_force and confirm negative NLL == joint_log_prob!
        dec_targets = {
            "action_indices": actions,
            "action_lens": jnp.sum(act_mask.astype(jnp.int32), axis=-1),
        }
        tf_out = model.apply(
            variables,
            self.batch["obs"],
            self.batch["options"],
            action_targets=dec_targets,
            deterministic=True,
            run_training_heads=False,
        )
        loss_fn_batch = {
            **self.batch,
            "targets": {
                **self.batch["targets"],
                **dec_targets,
            },
        }
        from ptcg.loss.loss import _compute_ar_policy_loss

        nll = _compute_ar_policy_loss(
            tf_out["ar_logits"], self.batch["obs"], self.batch["options"], loss_fn_batch["targets"]
        )
        np.testing.assert_allclose(-np.asarray(nll[:3]), np.asarray(dec["joint_log_prob"][:3]), atol=1e-5)

    def test_ptcg_former_overfit_multiselect_and_real_replay(self) -> None:
        # 1. Overfit synthetic single-select + multi-select with AR loss
        s0 = _make_sample(self.rng, self.parser_cfg, 6, [2], round_reward=1.0, min_count=1, max_count=1)
        s1 = _make_sample(self.rng, self.parser_cfg, 6, [1, 4], round_reward=-1.0, min_count=2, max_count=2)
        s1["obs"]["global_scalars"][:] = -1.0
        s1["obs"]["global_cats"][0] = 1
        batch2 = _to_jax(BCCollator(max_options=8)([s0, s1]))

        cfg = PTCGFormerConfig(
            d_model=64, num_layers=2, num_heads=4, d_ff=128, d_ff_option=128, dropout_rate=0.0
        )
        model = PTCGFormer(cfg=cfg)
        loss_cfg = BCLossConfig(policy_loss_type="ar_ce", value_loss_weight=0.5)
        params = model.init(
            jax.random.PRNGKey(0),
            batch2["obs"],
            batch2["options"],
            action_targets=batch2["targets"],
            deterministic=True,
            run_training_heads=False,
        )["params"]

        tx = optax.adamw(learning_rate=3e-3)
        opt_state = tx.init(params)

        @jax.jit
        def step(p: dict, o: optax.OptState) -> tuple[dict, optax.OptState, jax.Array]:
            def fn(cp: dict) -> tuple[jax.Array, dict]:
                out = model.apply(
                    {"params": cp},
                    batch2["obs"],
                    batch2["options"],
                    action_targets=batch2["targets"],
                    deterministic=True,
                    run_training_heads=False,
                )
                return compute_bc_loss_and_metrics(out, batch2, loss_cfg)

            (loss_val, _), g = jax.value_and_grad(fn, has_aux=True)(p)
            upd, no = tx.update(g, o, p)
            return optax.apply_updates(p, upd), no, loss_val

        init_l = None
        last_l = 0.0
        for i in range(60):
            params, opt_state, loss_val = step(params, opt_state)
            if i == 0:
                init_l = float(loss_val)
            last_l = float(loss_val)
        assert init_l is not None
        self.assertLess(last_l, init_l * 0.15)

        dec = model.apply(
            {"params": params},
            batch2["obs"],
            batch2["options"],
            rng=None,
            deterministic=True,
            method=PTCGFormer.decode_actions,
        )
        self.assertEqual(int(dec["actions"][0, 0]), 2)
        self.assertEqual(sorted([int(dec["actions"][1, 0]), int(dec["actions"][1, 1])]), [1, 4])

        # 2. Smoke check on real replay batch via BCCollator
        replay_files = sorted(RAW_REPLAY_DIR.glob("*.json"))[:1]
        if replay_files:
            trajs = parse_replay(load_replay_file(replay_files[0]), self.parser_cfg)
            real_samples = [
                {
                    "obs": {
                        "global_scalars": trajs[0].global_scalars[t],
                        "global_cats": trajs[0].global_cats[t],
                        "pkm_card_ids": trajs[0].pkm_card_ids[t],
                        "pkm_tool_ids": trajs[0].pkm_tool_ids[t],
                        "pkm_feats": trajs[0].pkm_feats[t],
                        "hand_card_ids": trajs[0].hand_card_ids[t],
                        "hand_lens": trajs[0].hand_lens[t],
                        "self_discard_ids": trajs[0].self_discard_ids[t],
                        "self_discard_lens": trajs[0].self_discard_lens[t],
                        "opp_discard_ids": trajs[0].opp_discard_ids[t],
                        "opp_discard_lens": trajs[0].opp_discard_lens[t],
                        "deck_card_ids_seq": trajs[0].deck_card_ids_seq[t],
                        "deck_card_counts": trajs[0].deck_card_counts[t],
                        "opp_events": trajs[0].opp_events[t],
                        "opp_event_lens": trajs[0].opp_event_lens[t],
                        "min_counts": trajs[0].min_counts[t],
                        "max_counts": trajs[0].max_counts[t],
                    },
                    "option_feats": trajs[0].option_feats[
                        trajs[0].option_offsets[t] : trajs[0].option_offsets[t + 1]
                    ],
                    "action_indices": trajs[0].action_indices[t],
                    "action_lens": trajs[0].action_lens[t],
                    "round_reward": trajs[0].round_reward,
                }
                for t in range(min(4, len(trajs[0].rewards)))
            ]
            real_batch = _to_jax(BCCollator(max_options=64)(real_samples))
            real_out = model.apply(
                {"params": params},
                real_batch["obs"],
                real_batch["options"],
                action_targets=real_batch["targets"],
                deterministic=True,
                run_training_heads=False,
            )
            self.assertEqual(real_out["logits"].shape, (len(real_samples), 64))
            self.assertTrue(bool(jnp.all(jnp.isfinite(real_out["win_prob"]))))


if __name__ == "__main__":
    unittest.main()
