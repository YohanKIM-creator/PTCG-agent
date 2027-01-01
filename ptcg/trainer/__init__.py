"""Trainers for PTCG (Behavioral Cloning and Online PPO League Self-Play)."""

from ptcg.trainer.bc_trainer import (
    BCTrainer,
    BCTrainerConfig,
    BCTrainState,
    predict_encoded_step,
)
from ptcg.trainer.ppo_trainer import (
    LeagueOpponentPool,
    PPOTrainer,
    PPOTrainerConfig,
    PPOTrainState,
    compute_gae,
)

__all__ = [
    "BCTrainer",
    "BCTrainerConfig",
    "BCTrainState",
    "LeagueOpponentPool",
    "PPOTrainer",
    "PPOTrainerConfig",
    "PPOTrainState",
    "compute_gae",
    "predict_encoded_step",
]
