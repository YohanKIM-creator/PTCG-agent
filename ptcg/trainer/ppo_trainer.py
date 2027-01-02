"""Online PPO League Self-Play trainer with Asymmetric Privileged Critic and KL-to-BC anchor."""

import functools
import json
import logging
import shutil
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state

from ptcg.datasets.collate import collate_encoded_steps
from ptcg.datasets.parser import EncodedStep
from ptcg.env.cabt_env import CabtEnv, decode_action_to_cabt
from ptcg.logger.logger import BaseLogger
from ptcg.loss.loss import _compute_ar_policy_loss
from ptcg.model.baseline import BaselinePolicyValueNet
from ptcg.model.common import count_parameters, make_safe_mask
from ptcg.model.model import PTCGFormer
from ptcg.utils.checkpoint import save_checkpoint, save_portable_checkpoint
from ptcg.utils.helpers import to_jax_tree, weight_decay_mask

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PPOTrainerConfig:
    """Hyperparameters for online PPO league self-play training."""

    num_updates: int = 100
    steps_per_update: int = 512
    ppo_epochs: int = 4
    minibatch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 0.5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    priv_value_coef: float = 0.5
    entropy_coef: float = 0.01
    kl_bc_coef: float = 0.05
    use_privileged_critic: bool = True
    league_snapshot_interval: int = 10
    max_league_size: int = 8
    self_play_prob: float = 0.5
    max_options: int = 64
    seed: int = 67
    save_interval_updates: int = 10
    output_dir: str = "outputs/ppo"
    backup_dir: str | None = None
    reset_value_heads: bool = False
    critic_warmup_updates: int = 0
    detach_obs_value: bool = True
    prize_shaping_coef: float = 0.0
    damage_shaping_coef: float = 0.0

    def __post_init__(self) -> None:
        if self.critic_warmup_updates < 0:
            raise ValueError(
                f"critic_warmup_updates must be >= 0, got {self.critic_warmup_updates}"
            )
        if self.prize_shaping_coef < 0.0 or self.damage_shaping_coef < 0.0:
            raise ValueError("Shaping coefficients must be >= 0.0")


class PPOTrainState(train_state.TrainState):
    """Flax TrainState carrying Dropout PRNGKey for PPO updates."""

    dropout_rng: jax.Array


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    last_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE) over a single-player trajectory segment.

    Args:
        rewards: Float array [T].
        values: Critic value estimates [T] in [-1, 1] (tanh(value_logit)).
        dones: Float/bool done indicators [T] (1.0 at round end).
        gamma: Discount factor.
        gae_lambda: GAE smoothing factor.
        last_value: Bootstrap value after step T-1 if dones[-1] == 0.

    Returns:
        Tuple (advantages [T], returns [T]) as float32 arrays.
    """
    n_steps = len(rewards)
    advantages = np.zeros(n_steps, dtype=np.float32)
    last_gae = 0.0

    for t in reversed(range(n_steps)):
        non_terminal = 1.0 - float(dones[t])
        next_val = float(last_value) if t == n_steps - 1 else float(values[t + 1])
        delta = float(rewards[t]) + gamma * next_val * non_terminal - float(values[t])
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values.astype(np.float32)
    return advantages, returns


def compute_step_potential(
    enc_step: EncodedStep,
    prize_coef: float,
    damage_coef: float,
) -> float:
    """Compute ego-centric zero-sum state potential Φ(s) from prize & damage advantage."""
    if prize_coef == 0.0 and damage_coef == 0.0:
        return 0.0
    prize_pot = float(enc_step.global_scalars[15]) - float(enc_step.global_scalars[10])
    pkm_feats = enc_step.pkm_feats
    half = pkm_feats.shape[0] // 2
    self_alive = pkm_feats[:half, 0] > 0.5
    opp_alive = pkm_feats[half:, 0] > 0.5
    self_dmg = float(np.sum(pkm_feats[:half, 5][self_alive]))
    opp_dmg = float(np.sum(pkm_feats[half:, 5][opp_alive]))
    dmg_pot = float(np.clip(0.4 * (opp_dmg - self_dmg), -1.0, 1.0))
    return prize_coef * prize_pot + damage_coef * dmg_pot


class LeagueOpponentPool:
    """Maintains historical parameter snapshots plus an optional permanent anchor."""

    def __init__(self, max_size: int = 8, anchor_params: Any | None = None) -> None:
        self._snapshots: deque[Any] = deque(maxlen=max(1, max_size))
        self._anchor: Any | None = (
            jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), anchor_params)
            if anchor_params is not None
            else None
        )

    def __len__(self) -> int:
        return len(self._snapshots) + (1 if self._anchor is not None else 0)

    def add(self, params: Any) -> None:
        frozen = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), params)
        self._snapshots.append(frozen)

    def sample(self, rng: np.random.Generator, current_params: Any, self_play_prob: float) -> Any:
        opponents = ([self._anchor] if self._anchor is not None else []) + list(self._snapshots)
        if not opponents or rng.random() < self_play_prob:
            return current_params
        idx = int(rng.integers(0, len(opponents)))
        return opponents[idx]


@dataclass(slots=True)
class _PlayerStepRecord:
    obs: dict[str, np.ndarray]
    options: dict[str, np.ndarray]
    actions: np.ndarray          # int32 [A]
    action_mask: np.ndarray      # bool [A]
    action_lens: int
    log_prob: float
    value: float
    privileged: dict[str, np.ndarray] | None
    potential: float = 0.0
    reward: float = 0.0
    done: bool = False


class PPOTrainer:
    """Online PPO trainer over CabtEnv supporting PTCGFormer (AR + V_priv) & Baseline."""

    def __init__(
        self,
        model: BaselinePolicyValueNet | PTCGFormer,
        env: CabtEnv,
        cfg: PPOTrainerConfig,
        exp_logger: BaseLogger,
        init_params: Any | None = None,
        bc_anchor_params: Any | None = None,
        full_config: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.is_ptcg_former = isinstance(model, PTCGFormer)
        if self.is_ptcg_former and cfg.detach_obs_value and not self.model.cfg.stop_grad_obs_value:
            self.model = PTCGFormer(cfg=replace(self.model.cfg, stop_grad_obs_value=True))
            logger.info("Detached obs_value_head gradients from Transformer backbone for PPO.")
        self.env = env
        self.cfg = cfg
        self.exp_logger = exp_logger
        self.bc_anchor_params = bc_anchor_params
        self.full_config = {
            **(full_config or {}),
            "parser": asdict(env.cfg.parser_cfg),
        }
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._np_rng = np.random.default_rng(cfg.seed)

        self.max_action_len = model.cfg.max_action_len if self.is_ptcg_former else 1

        # Initialize model parameters on a dummy reset observation if init_params is None
        rng = jax.random.PRNGKey(cfg.seed)
        init_rng, dropout_rng, self._rollout_rng = jax.random.split(rng, 3)

        critic_keys = ("obs_value_head", "priv_critic") if self.is_ptcg_former else ("value_head",)
        needs_fresh_init = init_params is None
        if init_params is not None and isinstance(init_params, dict):
            if self.is_ptcg_former:
                missing_belief = self.model.cfg.use_belief_head and "belief_head" not in init_params
                missing_priv = (
                    self.model.cfg.use_priv_critic
                    and cfg.use_privileged_critic
                    and "priv_critic" not in init_params
                )
                needs_fresh_init = missing_belief or missing_priv or cfg.reset_value_heads
            else:
                needs_fresh_init = cfg.reset_value_heads

        if needs_fresh_init:
            step0 = self.env.reset()
            if step0.encoded_step is None:
                raise RuntimeError("CabtEnv.reset() returned terminal state before first decision")
            dummy = to_jax_tree(collate_encoded_steps([step0.encoded_step], max_options=cfg.max_options))
            if self.is_ptcg_former:
                dummy_targets = {
                    "action_indices": jnp.zeros((1, self.max_action_len), dtype=jnp.int32),
                    "action_lens": jnp.ones((1,), dtype=jnp.int32),
                }
                priv_arg = None
                if cfg.use_privileged_critic and self.model.cfg.use_priv_critic:
                    if step0.privileged is not None:
                        priv_arg = jax.tree_util.tree_map(
                            lambda x: jnp.asarray(x)[None, ...], step0.privileged
                        )
                    else:
                        p_cfg = self.env.cfg.parser_cfg
                        priv_arg = {
                            "opp_hand_ids": jnp.zeros((1, p_cfg.max_hand), dtype=jnp.int32),
                            "opp_hand_mask": jnp.zeros((1, p_cfg.max_hand), dtype=bool),
                            "opp_deck_ids": jnp.zeros((1, p_cfg.max_unique_deck), dtype=jnp.int32),
                            "opp_deck_counts": jnp.zeros(
                                (1, p_cfg.max_unique_deck), dtype=jnp.float32
                            ),
                            "opp_deck_mask": jnp.zeros((1, p_cfg.max_unique_deck), dtype=bool),
                        }
                fresh_params = self.model.init(
                    init_rng,
                    dummy["obs"],
                    dummy["options"],
                    action_targets=dummy_targets,
                    privileged=priv_arg,
                    deterministic=True,
                    run_training_heads=True,
                )["params"]
            else:
                fresh_params = self.model.init(
                    init_rng, dummy["obs"], dummy["options"], deterministic=True
                )["params"]
            if init_params is None:
                params = fresh_params
            elif cfg.reset_value_heads:
                filtered_init = {k: v for k, v in init_params.items() if k not in critic_keys}
                params = {**fresh_params, **filtered_init}
                logger.info(
                    "Reset value heads (%s) from fresh initialization.", ", ".join(critic_keys)
                )
            else:
                params = {**fresh_params, **init_params}
        else:
            params = init_params

        self.num_params = count_parameters(params)
        self.league = LeagueOpponentPool(
            max_size=cfg.max_league_size,
            anchor_params=bc_anchor_params,
        )
        if bc_anchor_params is None:
            self.league.add(params)

        tx = optax.chain(
            optax.clip_by_global_norm(cfg.grad_clip_norm),
            optax.adamw(
                learning_rate=cfg.lr,
                weight_decay=cfg.weight_decay,
                mask=weight_decay_mask,
            ),
        )
        self.state = PPOTrainState.create(
            apply_fn=self.model.apply,
            params=params,
            tx=tx,
            dropout_rng=dropout_rng,
        )

        self._compile_fns()

    def _compile_fns(self) -> None:
        model = self.model
        is_former = self.is_ptcg_former
        cfg = self.cfg
        bc_anchor = self.bc_anchor_params

        @jax.jit
        def _act_fn(
            params: Any,
            obs: dict[str, jax.Array],
            options: dict[str, jax.Array],
            privileged: dict[str, jax.Array] | None,
            rng: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            if is_former:
                dec = model.apply(
                    {"params": params},
                    obs,
                    options,
                    rng=rng,
                    deterministic=True,
                    method=PTCGFormer.decode_actions,
                )
                value = 2.0 * jax.nn.sigmoid(dec["value_logit"]) - 1.0
                if privileged is not None and cfg.use_privileged_critic and model.cfg.use_priv_critic:
                    dummy_targets = {
                        "action_indices": dec["actions"],
                        "action_lens": jnp.maximum(dec["action_mask"].sum(axis=-1), 1),
                    }
                    full_out = model.apply(
                        {"params": params},
                        obs,
                        options,
                        action_targets=dummy_targets,
                        privileged=privileged,
                        deterministic=True,
                        run_training_heads=True,
                    )
                    if "priv_value_logit" in full_out:
                        value = 2.0 * jax.nn.sigmoid(full_out["priv_value_logit"]) - 1.0
                return dec["actions"], dec["action_mask"], dec["joint_log_prob"], value

            out = model.apply({"params": params}, obs, options, deterministic=True)
            safe_mask = make_safe_mask(options["option_mask"])
            safe_logits = jnp.where(safe_mask, out["raw_logits"], -1e9)
            log_probs = jax.nn.log_softmax(safe_logits, axis=-1)
            a0 = jax.random.categorical(rng, safe_logits, axis=-1).astype(jnp.int32)
            lp = log_probs[jnp.arange(a0.shape[0]), a0]
            return (
                a0[:, None],
                jnp.ones((a0.shape[0], 1), dtype=bool),
                lp,
                2.0 * jax.nn.sigmoid(out["value_logit"]) - 1.0,
            )

        @functools.partial(jax.jit, static_argnames=("critic_only",))
        def _ppo_update_step(
            state: PPOTrainState,
            mb: dict[str, Any],
            critic_only: bool = False,
        ) -> tuple[PPOTrainState, dict[str, jax.Array]]:
            next_rng = state.dropout_rng
            obs = mb["obs"]
            options = mb["options"]
            opt_mask = options["option_mask"]
            safe_mask = make_safe_mask(opt_mask)

            def _loss_fn(p: Any) -> tuple[jax.Array, dict[str, jax.Array]]:
                if is_former:
                    targets = {
                        "action_indices": mb["actions"],
                        "action_lens": mb["action_lens"],
                    }
                    # Keep deterministic=True to match _act_fn and prevent dropout ratio noise
                    out = state.apply_fn(
                        {"params": p},
                        obs,
                        options,
                        action_targets=targets,
                        privileged=mb.get("privileged"),
                        deterministic=True,
                        run_training_heads=True,
                    )
                    if "ar_logits" in out:
                        new_lp = -_compute_ar_policy_loss(out["ar_logits"], obs, options, targets)
                    else:
                        sl = jnp.where(safe_mask, out["raw_logits"], -1e9)
                        new_lp = jax.nn.log_softmax(sl, axis=-1)[
                            jnp.arange(sl.shape[0]), jnp.clip(mb["actions"][:, 0], 0, sl.shape[1] - 1)
                        ]
                else:
                    out = state.apply_fn(
                        {"params": p},
                        obs,
                        options,
                        deterministic=True,
                    )
                    sl = jnp.where(safe_mask, out["raw_logits"], -1e9)
                    new_lp = jax.nn.log_softmax(sl, axis=-1)[
                        jnp.arange(sl.shape[0]), jnp.clip(mb["actions"][:, 0], 0, sl.shape[1] - 1)
                    ]

                ratio = jnp.exp(new_lp - mb["old_log_prob"])
                adv = mb["advantages"]
                surr1 = ratio * adv
                surr2 = jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
                pg_loss = -jnp.mean(jnp.minimum(surr1, surr2))

                safe_logits = jnp.where(safe_mask, out["raw_logits"], -1e9)
                log_p0 = jax.nn.log_softmax(safe_logits, axis=-1)
                p0 = jax.nn.softmax(safe_logits, axis=-1)
                entropy = -jnp.mean(jnp.sum(jnp.where(safe_mask, p0 * log_p0, 0.0), axis=-1))

                v_obs_pred = 2.0 * jax.nn.sigmoid(out["value_logit"]) - 1.0
                v_loss = jnp.mean((v_obs_pred - mb["returns"]) ** 2)

                priv_v_loss = jnp.asarray(0.0, dtype=jnp.float32)
                if "priv_value_logit" in out and cfg.priv_value_coef > 0.0:
                    priv_pred = 2.0 * jax.nn.sigmoid(out["priv_value_logit"]) - 1.0
                    sq_err = (priv_pred - mb["returns"]) ** 2
                    priv_valid = mb.get("priv_valid")
                    if priv_valid is not None:
                        pw = priv_valid.astype(jnp.float32)
                        priv_v_loss = jnp.sum(sq_err * pw) / jnp.maximum(pw.sum(), 1.0)
                    else:
                        priv_v_loss = jnp.mean(sq_err)

                kl_bc = jnp.asarray(0.0, dtype=jnp.float32)
                if (not critic_only) and bc_anchor is not None and cfg.kl_bc_coef > 0.0:
                    if is_former:
                        bc_out = jax.lax.stop_gradient(
                            state.apply_fn(
                                {"params": bc_anchor},
                                obs,
                                options,
                                action_targets={"action_indices": mb["actions"], "action_lens": mb["action_lens"]},
                                deterministic=True,
                                run_training_heads=False,
                            )
                        )
                    else:
                        bc_out = jax.lax.stop_gradient(
                            state.apply_fn({"params": bc_anchor}, obs, options, deterministic=True)
                        )
                    bc_safe = jnp.where(safe_mask, bc_out["raw_logits"], -1e9)
                    bc_lp = jax.nn.log_softmax(bc_safe, axis=-1)
                    bc_p = jax.nn.softmax(bc_safe, axis=-1)
                    kl_bc = jnp.mean(jnp.sum(jnp.where(safe_mask, bc_p * (bc_lp - log_p0), 0.0), axis=-1))

                if critic_only:
                    total = cfg.value_coef * v_loss + cfg.priv_value_coef * priv_v_loss
                else:
                    total = (
                        pg_loss
                        + cfg.value_coef * v_loss
                        + cfg.priv_value_coef * priv_v_loss
                        - cfg.entropy_coef * entropy
                        + cfg.kl_bc_coef * kl_bc
                    )

                approx_kl = jnp.mean(mb["old_log_prob"] - new_lp)
                clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > cfg.clip_eps).astype(jnp.float32))
                return total, {
                    "total_loss": total,
                    "pg_loss": pg_loss,
                    "value_loss": v_loss,
                    "priv_value_loss": priv_v_loss,
                    "entropy": entropy,
                    "kl_bc": kl_bc,
                    "approx_kl": approx_kl,
                    "clip_frac": clip_frac,
                }

            (_, metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)
            critic_key_set = {"obs_value_head", "priv_critic", "value_head"}
            if critic_only and isinstance(grads, dict):
                grads = {
                    k: (v if k in critic_key_set else jax.tree_util.tree_map(jnp.zeros_like, v))
                    for k, v in grads.items()
                }
            new_state = state.apply_gradients(grads=grads).replace(dropout_rng=next_rng)
            if critic_only and isinstance(state.params, dict) and isinstance(new_state.params, dict):
                frozen_params = {
                    k: (new_state.params[k] if k in critic_key_set else state.params[k])
                    for k in new_state.params
                }
                new_state = new_state.replace(params=frozen_params)
            return new_state, metrics

        self._act_fn = _act_fn
        self._ppo_update_step = _ppo_update_step

    def _select_step_action(
        self,
        params: Any,
        enc_step: EncodedStep,
        privileged: dict[str, np.ndarray] | None,
    ) -> tuple[list[int], np.ndarray, np.ndarray, int, float, float]:
        collated = collate_encoded_steps([enc_step], max_options=self.cfg.max_options)
        jax_batch = to_jax_tree(collated)
        priv_jax = (
            jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None, ...], privileged)
            if (privileged is not None and self.cfg.use_privileged_critic and self.is_ptcg_former)
            else None
        )
        self._rollout_rng, act_rng = jax.random.split(self._rollout_rng)
        actions, act_mask, log_prob, value = self._act_fn(
            params, jax_batch["obs"], jax_batch["options"], priv_jax, act_rng
        )
        act_np = np.asarray(jax.device_get(actions[0]), dtype=np.int32)
        mask_np = np.asarray(jax.device_get(act_mask[0]), dtype=bool)
        act_len = max(1, int(mask_np.sum()))
        cabt_action = decode_action_to_cabt(act_np, mask_np, enc_step)
        return (
            cabt_action,
            act_np,
            mask_np,
            act_len,
            float(jax.device_get(log_prob[0])),
            float(jax.device_get(value[0])),
        )

    def _flush_segment(
        self,
        records: list[_PlayerStepRecord],
        flat_records: list[_PlayerStepRecord],
        flat_adv: list[np.ndarray],
        flat_ret: list[np.ndarray],
        last_value: float = 0.0,
        last_potential: float = 0.0,
    ) -> None:
        if not records:
            return
        rewards = np.asarray([r.reward for r in records], dtype=np.float32)
        values = np.asarray([r.value for r in records], dtype=np.float32)
        dones = np.asarray([float(r.done) for r in records], dtype=np.float32)
        if self.cfg.prize_shaping_coef > 0.0 or self.cfg.damage_shaping_coef > 0.0:
            pots = np.asarray([r.potential for r in records], dtype=np.float32)
            next_pots = np.empty_like(pots)
            next_pots[:-1] = pots[1:]
            next_pots[-1] = float(last_potential)
            non_terminal = 1.0 - dones
            rewards = rewards + (self.cfg.gamma * next_pots * non_terminal - pots)
        adv, ret = compute_gae(
            rewards,
            values,
            dones,
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
            last_value=last_value,
        )
        ret = np.clip(ret, -1.0, 1.0)
        flat_records.extend(records)
        flat_adv.append(adv)
        flat_ret.append(ret)
        records.clear()

    def _collect_rollout(self) -> tuple[dict[str, Any], dict[str, float]]:
        opp_params = self.league.sample(self._np_rng, self.state.params, self.cfg.self_play_prob)
        self_play = opp_params is self.state.params

        p_bufs: tuple[list[_PlayerStepRecord], list[_PlayerStepRecord]] = ([], [])
        flat_records: list[_PlayerStepRecord] = []
        flat_adv: list[np.ndarray] = []
        flat_ret: list[np.ndarray] = []

        rounds_finished = 0
        p0_round_wins = 0.0
        collected = 0

        step_out = self.env.reset()
        while collected < self.cfg.steps_per_update:
            if step_out.done or step_out.encoded_step is None:
                for pid in (0, 1):
                    if p_bufs[pid]:
                        p_bufs[pid][-1].reward = float(step_out.rewards[pid])
                        p_bufs[pid][-1].done = True
                        self._flush_segment(p_bufs[pid], flat_records, flat_adv, flat_ret)
                opp_params = self.league.sample(self._np_rng, self.state.params, self.cfg.self_play_prob)
                self_play = opp_params is self.state.params
                step_out = self.env.reset()
                continue

            pid = step_out.active_player
            actor_params = self.state.params if pid == 0 else opp_params
            cabt_act, act_arr, act_mask, act_len, lp, val = self._select_step_action(
                actor_params, step_out.encoded_step, step_out.privileged
            )

            # Record transitions for player 0 (and player 1 when playing current self-play)
            if pid == 0 or self_play:
                collated_single = collate_encoded_steps(
                    [step_out.encoded_step], max_options=self.cfg.max_options
                )
                p_bufs[pid].append(
                    _PlayerStepRecord(
                        obs={k: v[0] for k, v in collated_single["obs"].items()},
                        options={k: v[0] for k, v in collated_single["options"].items()},
                        actions=act_arr,
                        action_mask=act_mask,
                        action_lens=act_len,
                        log_prob=lp,
                        value=val,
                        privileged=step_out.privileged,
                        potential=compute_step_potential(
                            step_out.encoded_step,
                            self.cfg.prize_shaping_coef,
                            self.cfg.damage_shaping_coef,
                        ),
                    )
                )
                collected += 1

            step_out = self.env.step(cabt_act)
            if step_out.round_done:
                rounds_finished += 1
                if step_out.rewards[0] > 0:
                    p0_round_wins += 1.0
                for p in (0, 1):
                    if p_bufs[p]:
                        p_bufs[p][-1].reward = float(step_out.rewards[p])
                        p_bufs[p][-1].done = True
                        self._flush_segment(p_bufs[p], flat_records, flat_adv, flat_ret)

        # Flush any truncated in-progress trajectories with critic bootstrap
        boot_vals = (0.0, 0.0)
        boot_pots = (0.0, 0.0)
        if not step_out.done and step_out.encoded_step is not None:
            active_p = step_out.active_player
            actor_p = self.state.params if active_p == 0 else opp_params
            _, _, _, _, _, boot_v = self._select_step_action(
                actor_p, step_out.encoded_step, step_out.privileged
            )
            boot_vals = (boot_v, -boot_v) if active_p == 0 else (-boot_v, boot_v)
            boot_pot = compute_step_potential(
                step_out.encoded_step,
                self.cfg.prize_shaping_coef,
                self.cfg.damage_shaping_coef,
            )
            boot_pots = (boot_pot, -boot_pot) if active_p == 0 else (-boot_pot, boot_pot)
        for p in (0, 1):
            self._flush_segment(
                p_bufs[p],
                flat_records,
                flat_adv,
                flat_ret,
                last_value=boot_vals[p],
                last_potential=boot_pots[p],
            )

        adv_arr = np.concatenate(flat_adv, axis=0)
        ret_arr = np.concatenate(flat_ret, axis=0)
        adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

        obs_tree = {
            k: np.stack([r.obs[k] for r in flat_records], axis=0)
            for k in flat_records[0].obs
        }
        opt_tree = {
            k: np.stack([r.options[k] for r in flat_records], axis=0)
            for k in flat_records[0].options
        }
        rollout: dict[str, Any] = {
            "obs": obs_tree,
            "options": opt_tree,
            "actions": np.stack([r.actions for r in flat_records], axis=0),
            "action_lens": np.asarray([r.action_lens for r in flat_records], dtype=np.int32),
            "old_log_prob": np.asarray([r.log_prob for r in flat_records], dtype=np.float32),
            "advantages": adv_arr.astype(np.float32),
            "returns": ret_arr.astype(np.float32),
        }
        sample_priv = next((r.privileged for r in flat_records if r.privileged is not None), None)
        priv_valid = np.asarray([r.privileged is not None for r in flat_records], dtype=bool)
        if sample_priv is not None:
            zero_priv = {k: np.zeros_like(v) for k, v in sample_priv.items()}
            rollout["privileged"] = {
                k: np.stack(
                    [
                        (r.privileged[k] if r.privileged is not None else zero_priv[k])
                        for r in flat_records
                    ],
                    axis=0,
                )
                for k in sample_priv
            }
            rollout["priv_valid"] = priv_valid

        rollout_stats = {
            "rollout_steps": float(len(flat_records)),
            "rounds_finished": float(rounds_finished),
            "p0_winrate": (p0_round_wins / rounds_finished) if rounds_finished > 0 else 0.0,
            "mean_return": float(ret_arr.mean()),
            "priv_valid_frac": float(priv_valid.mean()) if len(flat_records) > 0 else 0.0,
        }
        return rollout, rollout_stats

    def _sync_backup(
        self,
        update: int,
        metrics: dict[str, float],
        *,
        include_checkpoint: bool = True,
    ) -> None:
        if not self.cfg.backup_dir:
            return
        try:
            dst = Path(self.cfg.backup_dir)
            dst.mkdir(parents=True, exist_ok=True)
            if include_checkpoint:
                save_portable_checkpoint(
                    dst / "checkpoints" / "last",
                    self.state.params,
                    config=self.full_config,
                    metrics={"update": update, **metrics},
                    inference_only=False,
                )
            for fname in ("config.yaml", "run_params.json", "metrics.jsonl", "summary.json"):
                src_file = self.output_dir / fname
                if src_file.exists():
                    shutil.copy2(src_file, dst / fname)
        except Exception as exc:
            logger.warning("Backup to %s failed: %s", self.cfg.backup_dir, exc)

    def fit(self) -> dict[str, Any]:
        """Run online PPO self-play training updates and save checkpoints."""
        logger.info(
            "Starting PPO training (%s): params=%d, updates=%d, steps_per_update=%d",
            type(self.model).__name__,
            self.num_params,
            self.cfg.num_updates,
            self.cfg.steps_per_update,
        )
        self.exp_logger.log_params(
            {
                "model_class": type(self.model).__name__,
                "num_params": self.num_params,
                "model": asdict(self.model.cfg),
                "ppo": asdict(self.cfg),
            }
        )

        t_start = time.perf_counter()
        last_metrics: dict[str, float] = {}

        for update in range(1, self.cfg.num_updates + 1):
            critic_only = update <= self.cfg.critic_warmup_updates
            rollout, r_stats = self._collect_rollout()
            n_samples = int(rollout["advantages"].shape[0])
            mb_size = min(self.cfg.minibatch_size, n_samples)

            ep_metrics: dict[str, list[float]] = {}
            for _ in range(self.cfg.ppo_epochs):
                perm = self._np_rng.permutation(n_samples)
                for start in range(0, n_samples - mb_size + 1, mb_size):
                    idx = perm[start : start + mb_size]
                    mb_np = jax.tree_util.tree_map(lambda arr: arr[idx], rollout)
                    mb_jax = to_jax_tree(mb_np)
                    self.state, m = self._ppo_update_step(
                        self.state, mb_jax, critic_only=critic_only
                    )
                    for k, v in jax.device_get(m).items():
                        ep_metrics.setdefault(k, []).append(float(v))

            last_metrics = {
                **r_stats,
                **{k: float(np.mean(v)) for k, v in ep_metrics.items()},
                "league_size": float(len(self.league)),
            }
            self.exp_logger.log_metrics(last_metrics, step=update, prefix="ppo")
            logger.info(
                "upd=%d/%d (%s) rds=%.0f p0_wr=%.2f ret=%+.3f v_loss=%.4f pv_loss=%.4f (pv=%.2f) kl_bc=%.4f app_kl=%.4f clip=%.3f ent=%.3f",
                update,
                self.cfg.num_updates,
                "warmup" if critic_only else "ppo",
                last_metrics["rounds_finished"],
                last_metrics["p0_winrate"],
                last_metrics["mean_return"],
                last_metrics["value_loss"],
                last_metrics["priv_value_loss"],
                last_metrics["priv_valid_frac"],
                last_metrics["kl_bc"],
                last_metrics["approx_kl"],
                last_metrics["clip_frac"],
                last_metrics["entropy"],
            )

            if (not critic_only) and (update % self.cfg.league_snapshot_interval == 0):
                self.league.add(self.state.params)

            if update % self.cfg.save_interval_updates == 0 or update == self.cfg.num_updates:
                save_checkpoint(
                    self.output_dir / "checkpoints" / "last",
                    self.state.params,
                    config=self.full_config,
                    metrics={"update": update, **last_metrics},
                )
                self._sync_backup(update, last_metrics, include_checkpoint=True)

        self.exp_logger.close()
        summary = {
            "model_class": type(self.model).__name__,
            "num_params": self.num_params,
            "num_updates": self.cfg.num_updates,
            "total_time_sec": time.perf_counter() - t_start,
            "last_metrics": last_metrics,
            "last_checkpoint_dir": str(self.output_dir / "checkpoints" / "last"),
        }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        self._sync_backup(self.cfg.num_updates, last_metrics, include_checkpoint=False)
        return summary
