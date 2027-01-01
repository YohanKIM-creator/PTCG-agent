"""Hydra training entrypoint for PTCG (Baseline & PTCG-Former, BC & Online PPO)."""

import logging
from pathlib import Path
from typing import Any

import hydra
import jax
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

from ptcg.datasets.collate import BCCollator
from ptcg.datasets.dataset import (
    BCDatasetConfig,
    ShardAwareBatchSampler,
    ShardDataset,
)
from ptcg.env import CabtEnv, CabtEnvConfig
from ptcg.logger import build_logger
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
)
from ptcg.utils import load_checkpoint

logger = logging.getLogger(__name__)


def build_model(model_cfg: dict[str, Any]) -> BaselinePolicyValueNet | PTCGFormer:
    """Instantiate BaselinePolicyValueNet or PTCGFormer from resolved Hydra model config."""
    cfg_dict = dict(model_cfg)
    model_name = str(cfg_dict.pop("name", "baseline")).lower()
    if model_name in ("ptcg_former", "former", "main"):
        return PTCGFormer(cfg=PTCGFormerConfig(**cfg_dict))
    if model_name == "baseline":
        return BaselinePolicyValueNet(cfg=BaselineModelConfig(**cfg_dict))
    raise ValueError(f"Unknown model.name={model_name!r}; expected 'baseline' or 'ptcg_former'")


def _run_bc(
    resolved_cfg: dict[str, Any],
    model: BaselinePolicyValueNet | PTCGFormer,
    exp_logger: Any,
    output_dir: Path,
) -> None:
    data_cfg = resolved_cfg["data"]
    train_ds = ShardDataset(BCDatasetConfig(**data_cfg["train_dataset"]))
    val_ds = ShardDataset(BCDatasetConfig(**data_cfg["val_dataset"]))
    logger.info(
        "Loaded BC datasets: train=%d steps (%d raw), val=%d steps (%d raw)",
        len(train_ds),
        train_ds.total_raw_steps,
        len(val_ds),
        val_ds.total_raw_steps,
    )

    train_sampler = ShardAwareBatchSampler(train_ds, **data_cfg["train_sampler"])
    val_sampler = (
        ShardAwareBatchSampler(val_ds, **data_cfg["val_sampler"])
        if len(val_ds) > 0
        else None
    )

    belief_vocab = (
        model.cfg.belief_vocab_size if isinstance(model, PTCGFormer) else 2048
    )
    train_collator = BCCollator(**data_cfg["train_collator"], belief_vocab_size=belief_vocab)
    val_collator = BCCollator(**data_cfg["val_collator"], belief_vocab_size=belief_vocab)

    loss_cfg = BCLossConfig(**resolved_cfg["train"]["loss"])
    trainer_cfg = BCTrainerConfig(**resolved_cfg["train"]["trainer"])

    trainer = BCTrainer(
        model=model,
        loss_cfg=loss_cfg,
        trainer_cfg=trainer_cfg,
        train_dataset=train_ds,
        val_dataset=val_ds if val_sampler is not None else None,
        train_sampler=train_sampler,
        val_sampler=val_sampler,
        train_collator=train_collator,
        val_collator=val_collator,
        exp_logger=exp_logger,
        full_config=resolved_cfg,
    )
    summary = trainer.fit()
    logger.info(
        "BC finished in %.1fs | best_epoch=%s %s=%s -> %s",
        summary["total_time_sec"],
        summary["best_epoch"],
        summary["best_metric_name"],
        f"{summary['best_metric_value']:.4f}" if summary["best_metric_value"] is not None else "n/a",
        output_dir / "summary.json",
    )


def _run_ppo(
    resolved_cfg: dict[str, Any],
    model: BaselinePolicyValueNet | PTCGFormer,
    exp_logger: Any,
    output_dir: Path,
) -> None:
    env_dict = dict(resolved_cfg["env"])
    if env_dict.get("deck_paths") is not None:
        env_dict["deck_paths"] = tuple(env_dict["deck_paths"])
    env = CabtEnv(cfg=CabtEnvConfig(**env_dict))

    train_dict = dict(resolved_cfg["train"])
    train_dict.pop("mode", None)
    bc_ckpt = train_dict.pop("bc_checkpoint", None)
    ppo_cfg = PPOTrainerConfig(**train_dict)

    init_params = None
    bc_anchor_params = None
    if bc_ckpt:
        restored, _, _ = load_checkpoint(bc_ckpt)
        init_params = restored
        bc_anchor_params = jax.tree_util.tree_map(lambda x: x, restored)
        logger.info("Loaded BC warm-start + KL anchor from %s", bc_ckpt)

    trainer = PPOTrainer(
        model=model,
        env=env,
        cfg=ppo_cfg,
        exp_logger=exp_logger,
        init_params=init_params,
        bc_anchor_params=bc_anchor_params,
        full_config=resolved_cfg,
    )
    summary = trainer.fit()
    logger.info(
        "PPO finished in %.1fs (%d updates) -> %s",
        summary["total_time_sec"],
        summary["num_updates"],
        output_dir / "summary.json",
    )


@hydra.main(config_path="ptcg/configs", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    load_dotenv()
    resolved_cfg: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")

    model = build_model(resolved_cfg["model"])
    exp_logger = build_logger(resolved_cfg["logger"], output_dir=output_dir, run_name=cfg.run_name)

    mode = str(resolved_cfg["train"].get("mode", "bc")).lower()
    if mode == "bc":
        _run_bc(resolved_cfg, model, exp_logger, output_dir)
    elif mode == "ppo":
        _run_ppo(resolved_cfg, model, exp_logger, output_dir)
    else:
        raise ValueError(f"Unknown train.mode={mode!r}; expected 'bc' or 'ppo'")


if __name__ == "__main__":
    main()
