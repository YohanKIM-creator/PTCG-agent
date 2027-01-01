"""JIT-compiled JAX/Flax Behavioral Cloning trainer for Baseline & PTCG-Former."""

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import numpy as np
import optax
from flax.training import train_state

from ptcg.datasets.collate import BCCollator, collate_encoded_steps
from ptcg.datasets.dataset import ShardAwareBatchSampler, ShardDataset, iter_batches
from ptcg.datasets.parser import EncodedStep, select_top_k_action
from ptcg.env.cabt_env import decode_action_to_cabt
from ptcg.logger.logger import BaseLogger
from ptcg.loss.loss import (
    BCLossConfig,
    aggregate_metric_sums,
    compute_bc_loss_and_metrics,
)
from ptcg.model.baseline import BaselinePolicyValueNet
from ptcg.model.common import count_parameters
from ptcg.model.model import PTCGFormer
from ptcg.utils.checkpoint import save_checkpoint
from ptcg.utils.helpers import (
    build_warmup_cosine_schedule,
    to_jax_tree,
    weight_decay_mask,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BCTrainerConfig:
    """Hyperparameters and runtime settings for BCTrainer."""

    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    min_lr_ratio: float = 0.05
    grad_clip_norm: float = 1.0
    seed: int = 67
    log_every_steps: int = 100
    eval_every_epochs: int = 1
    max_steps_per_epoch: int | None = None
    max_val_steps: int | None = None
    output_dir: str = "outputs/bc"
    save_best_metric: str = "top1_acc"
    save_best_mode: str = "max"
    run_training_heads: bool = False

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.save_best_mode not in ("max", "min"):
            raise ValueError(
                f"save_best_mode must be 'max' or 'min', got {self.save_best_mode!r}"
            )


class BCTrainState(train_state.TrainState):
    """Flax TrainState carrying the PRNG key for Dropout."""

    dropout_rng: jax.Array


def _forward_model(
    apply_fn: Any,
    params: Any,
    is_ptcg_former: bool,
    batch: dict[str, Any],
    deterministic: bool,
    run_training_heads: bool,
    rngs: dict[str, jax.Array] | None = None,
) -> dict[str, jax.Array]:
    kwargs: dict[str, Any] = {"deterministic": deterministic}
    if rngs is not None:
        kwargs["rngs"] = rngs
    if is_ptcg_former:
        return apply_fn(
            {"params": params},
            batch["obs"],
            batch["options"],
            action_targets=batch["targets"],
            privileged=batch.get("privileged"),
            run_training_heads=run_training_heads,
            **kwargs,
        )
    return apply_fn({"params": params}, batch["obs"], batch["options"], **kwargs)


def _accumulate_sums(acc: dict[str, float], batch_metrics: dict[str, jax.Array]) -> None:
    host_metrics = jax.device_get(batch_metrics)
    for k, v in host_metrics.items():
        if k == "grad_norm":
            continue
        acc[k] = acc.get(k, 0.0) + float(v)


def predict_encoded_step(
    params: Any,
    model: BaselinePolicyValueNet | PTCGFormer,
    enc_step: EncodedStep,
    max_options: int = 64,
) -> tuple[list[int], float]:
    """Run deterministic policy + value inference on a single online EncodedStep."""
    np_batch = collate_encoded_steps(
        [enc_step],
        max_options=max_options,
        shift_option_slots=True,
    )
    jax_batch = to_jax_tree(np_batch)

    if isinstance(model, PTCGFormer):
        dec = model.apply(
            {"params": params},
            jax_batch["obs"],
            jax_batch["options"],
            rng=None,
            deterministic=True,
            method=PTCGFormer.decode_actions,
        )
        act_idx = np.asarray(jax.device_get(dec["actions"][0]))
        act_mask = np.asarray(jax.device_get(dec["action_mask"][0]))
        win_prob = float(jax.device_get(dec["win_prob"][0]))
        return decode_action_to_cabt(act_idx, act_mask, enc_step), win_prob

    outputs = model.apply(
        {"params": params},
        jax_batch["obs"],
        jax_batch["options"],
        deterministic=True,
    )
    scores = np.asarray(jax.device_get(outputs["logits"][0]), dtype=np.float32)
    win_prob = float(jax.device_get(outputs["win_prob"][0]))
    return select_top_k_action(scores, enc_step), win_prob


class BCTrainer:
    """End-to-end Behavioral Cloning trainer for BaselinePolicyValueNet and PTCGFormer."""

    def __init__(
        self,
        model: BaselinePolicyValueNet | PTCGFormer,
        loss_cfg: BCLossConfig,
        trainer_cfg: BCTrainerConfig,
        train_dataset: ShardDataset,
        val_dataset: ShardDataset | None,
        train_sampler: ShardAwareBatchSampler,
        val_sampler: ShardAwareBatchSampler | None,
        train_collator: BCCollator,
        val_collator: BCCollator | None,
        exp_logger: BaseLogger,
        full_config: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.is_ptcg_former = isinstance(model, PTCGFormer)
        self.loss_cfg = loss_cfg
        self.cfg = trainer_cfg
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.train_sampler = train_sampler
        self.val_sampler = val_sampler
        self.train_collator = train_collator
        self.val_collator = val_collator
        self.exp_logger = exp_logger
        self.full_config = {
            **(full_config or {}),
            "parser": asdict(train_dataset.parser_cfg),
        }
        self.output_dir = Path(trainer_cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if len(self.train_sampler) == 0:
            raise ValueError(
                f"Train sampler has 0 batches (dataset len={len(train_dataset)}, "
                f"batch_size={train_sampler.batch_size}, drop_last={train_sampler.drop_last})."
            )

        steps_per_epoch = len(self.train_sampler)
        if trainer_cfg.max_steps_per_epoch is not None:
            steps_per_epoch = min(steps_per_epoch, trainer_cfg.max_steps_per_epoch)
        self.total_planned_steps = max(1, steps_per_epoch * trainer_cfg.epochs)

        # Initialize parameters on the first training batch
        first_batch_idx = next(iter(self.train_sampler))
        init_batch = to_jax_tree(
            self.train_collator([self.train_dataset[i] for i in first_batch_idx])
        )
        rng = jax.random.PRNGKey(trainer_cfg.seed)
        init_rng, dropout_rng = jax.random.split(rng)

        if self.is_ptcg_former:
            variables = self.model.init(
                init_rng,
                init_batch["obs"],
                init_batch["options"],
                action_targets=init_batch["targets"],
                privileged=init_batch.get("privileged"),
                deterministic=True,
                run_training_heads=trainer_cfg.run_training_heads,
            )
        else:
            variables = self.model.init(
                init_rng,
                init_batch["obs"],
                init_batch["options"],
                deterministic=True,
            )

        params = variables["params"]
        self.num_params = count_parameters(params)

        self.lr_schedule = build_warmup_cosine_schedule(
            lr=trainer_cfg.lr,
            total_steps=self.total_planned_steps,
            warmup_steps=trainer_cfg.warmup_steps,
            min_lr_ratio=trainer_cfg.min_lr_ratio,
        )
        tx = optax.chain(
            optax.clip_by_global_norm(trainer_cfg.grad_clip_norm),
            optax.adamw(
                learning_rate=self.lr_schedule,
                weight_decay=trainer_cfg.weight_decay,
                mask=weight_decay_mask,
            ),
        )
        self.state = BCTrainState.create(
            apply_fn=self.model.apply,
            params=params,
            tx=tx,
            dropout_rng=dropout_rng,
        )

        loss_cfg_local = self.loss_cfg
        is_former = self.is_ptcg_former
        run_heads = trainer_cfg.run_training_heads
        apply_fn = self.model.apply

        @jax.jit
        def _train_step(
            state: BCTrainState, batch: dict[str, Any]
        ) -> tuple[BCTrainState, dict[str, jax.Array]]:
            step_rng, next_rng = jax.random.split(state.dropout_rng)

            def _loss_fn(p: Any) -> tuple[jax.Array, dict[str, jax.Array]]:
                outputs = _forward_model(
                    state.apply_fn,
                    p,
                    is_former,
                    batch,
                    deterministic=False,
                    run_training_heads=run_heads,
                    rngs={"dropout": step_rng},
                )
                return compute_bc_loss_and_metrics(
                    outputs,
                    batch,
                    loss_cfg_local,
                    privileged_targets=batch.get("privileged_targets"),
                )

            (_, metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(state.params)
            grad_norm = optax.global_norm(grads)
            new_state = state.apply_gradients(grads=grads).replace(dropout_rng=next_rng)
            return new_state, {**metrics, "grad_norm": grad_norm}

        @jax.jit
        def _eval_step(params: Any, batch: dict[str, Any]) -> dict[str, jax.Array]:
            outputs = _forward_model(
                apply_fn,
                params,
                is_former,
                batch,
                deterministic=True,
                run_training_heads=run_heads,
                rngs=None,
            )
            _, metrics = compute_bc_loss_and_metrics(
                outputs,
                batch,
                loss_cfg_local,
                privileged_targets=batch.get("privileged_targets"),
            )
            return metrics

        self._train_step = _train_step
        self._eval_step = _eval_step

    def evaluate(self) -> dict[str, float]:
        """Evaluate current parameters on the validation split."""
        if (
            self.val_dataset is None
            or self.val_sampler is None
            or self.val_collator is None
            or len(self.val_sampler) == 0
        ):
            return {}

        self.val_sampler.set_epoch(0)
        val_sums: dict[str, float] = {}
        for step_idx, np_batch in enumerate(
            iter_batches(self.val_dataset, self.val_sampler, self.val_collator)
        ):
            if self.cfg.max_val_steps is not None and step_idx >= self.cfg.max_val_steps:
                break
            jax_batch = to_jax_tree(np_batch)
            metrics = self._eval_step(self.state.params, jax_batch)
            _accumulate_sums(val_sums, metrics)

        return aggregate_metric_sums(val_sums)

    def _is_better(self, candidate: float, best: float | None) -> bool:
        if best is None:
            return True
        if self.cfg.save_best_mode == "max":
            return candidate > best
        return candidate < best

    def fit(self) -> dict[str, Any]:
        """Run full BC training, periodic validation, and Orbax checkpointing."""
        logger.info(
            "Starting BC training (%s): params=%d, train_batches=%d, val_batches=%d, epochs=%d",
            type(self.model).__name__,
            self.num_params,
            len(self.train_sampler),
            len(self.val_sampler) if self.val_sampler is not None else 0,
            self.cfg.epochs,
        )
        self.exp_logger.log_params(
            {
                "model_class": type(self.model).__name__,
                "num_params": self.num_params,
                "model": asdict(self.model.cfg),
                "loss": asdict(self.loss_cfg),
                "trainer": asdict(self.cfg),
            }
        )

        global_step = 0
        best_metric_val: float | None = None
        best_epoch = 0
        best_val_metrics: dict[str, float] = {}
        last_train_metrics: dict[str, float] = {}
        last_val_metrics: dict[str, float] = {}
        best_ckpt_dir = self.output_dir / "checkpoints" / "best"
        last_ckpt_dir = self.output_dir / "checkpoints" / "last"
        t_start = time.perf_counter()

        for epoch in range(1, self.cfg.epochs + 1):
            t_ep = time.perf_counter()
            self.train_sampler.set_epoch(epoch - 1)
            train_sums: dict[str, float] = {}
            window_sums: dict[str, float] = {}
            steps_in_epoch = 0

            for step_idx, np_batch in enumerate(
                iter_batches(self.train_dataset, self.train_sampler, self.train_collator)
            ):
                if (
                    self.cfg.max_steps_per_epoch is not None
                    and step_idx >= self.cfg.max_steps_per_epoch
                ):
                    break

                jax_batch = to_jax_tree(np_batch)
                self.state, batch_metrics = self._train_step(self.state, jax_batch)
                _accumulate_sums(train_sums, batch_metrics)
                _accumulate_sums(window_sums, batch_metrics)
                global_step += 1
                steps_in_epoch += 1

                if (
                    self.cfg.log_every_steps > 0
                    and global_step % self.cfg.log_every_steps == 0
                ):
                    win_rates = aggregate_metric_sums(window_sums)
                    lr_val = (
                        float(self.lr_schedule(global_step - 1))
                        if callable(self.lr_schedule)
                        else float(self.lr_schedule)
                    )
                    win_rates["lr"] = lr_val
                    win_rates["grad_norm"] = float(jax.device_get(batch_metrics["grad_norm"]))
                    self.exp_logger.log_metrics(win_rates, step=global_step, prefix="train_step")
                    logger.info(
                        "step=%d epoch=%d/%d loss=%.4f pi=%.4f val=%.4f top1=%.4f exact=%.4f lr=%.2e",
                        global_step,
                        epoch,
                        self.cfg.epochs,
                        win_rates["total_loss"],
                        win_rates["policy_loss"],
                        win_rates["value_loss"],
                        win_rates["top1_acc"],
                        win_rates["exact_set_acc"],
                        lr_val,
                    )
                    window_sums.clear()

            last_train_metrics = aggregate_metric_sums(train_sums)
            last_train_metrics["epoch_time_sec"] = time.perf_counter() - t_ep
            last_train_metrics["steps_per_sec"] = steps_in_epoch / max(
                last_train_metrics["epoch_time_sec"], 1e-6
            )
            self.exp_logger.log_metrics(last_train_metrics, step=epoch, prefix="train_epoch")

            should_eval = epoch % self.cfg.eval_every_epochs == 0 or epoch == self.cfg.epochs
            if should_eval:
                val_metrics = self.evaluate()
                if val_metrics:
                    last_val_metrics = val_metrics
                    self.exp_logger.log_metrics(val_metrics, step=epoch, prefix="val")
                    metric_key = self.cfg.save_best_metric
                    cand_val = float(val_metrics.get(metric_key, val_metrics["top1_acc"]))
                    if self._is_better(cand_val, best_metric_val):
                        best_metric_val = cand_val
                        best_epoch = epoch
                        best_val_metrics = dict(val_metrics)
                        save_checkpoint(
                            best_ckpt_dir,
                            self.state.params,
                            config=self.full_config,
                            metrics={"epoch": epoch, **val_metrics},
                        )

        save_checkpoint(
            last_ckpt_dir,
            self.state.params,
            config=self.full_config,
            metrics={"epoch": self.cfg.epochs, **(last_val_metrics or last_train_metrics)},
        )
        self.exp_logger.close()

        summary = {
            "model_class": type(self.model).__name__,
            "num_params": self.num_params,
            "total_steps": global_step,
            "total_time_sec": time.perf_counter() - t_start,
            "best_epoch": best_epoch,
            "best_metric_name": self.cfg.save_best_metric,
            "best_metric_value": best_metric_val,
            "best_val_metrics": best_val_metrics,
            "last_train_metrics": last_train_metrics,
            "last_val_metrics": last_val_metrics,
            "best_checkpoint_dir": str(best_ckpt_dir) if best_val_metrics else None,
            "last_checkpoint_dir": str(last_ckpt_dir),
        }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
