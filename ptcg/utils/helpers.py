"""Pure-JAX PyTree, Optax schedule, and deck loading helpers."""

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def to_jax_tree(tree: Any) -> Any:
    """Convert a NumPy/Python nested PyTree to JAX arrays."""
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x), tree)


def to_numpy_tree(tree: Any) -> Any:
    """Move a JAX PyTree onto host NumPy arrays."""
    return jax.tree_util.tree_map(lambda x: np.asarray(jax.device_get(x)), tree)


def weight_decay_mask(params: Any) -> Any:
    """Apply weight decay only to >=2D weights (skip biases and Norm scales)."""
    return jax.tree_util.tree_map(
        lambda x: hasattr(x, "ndim") and x.ndim > 1,
        params,
    )


def build_warmup_cosine_schedule(
    lr: float,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
) -> Any:
    """Create a warmup + cosine decay schedule, handling short smoke runs safely."""
    import optax

    if total_steps > warmup_steps and warmup_steps > 0:
        return optax.warmup_cosine_decay_schedule(
            init_value=lr * 0.05,
            peak_value=lr,
            warmup_steps=warmup_steps,
            decay_steps=total_steps,
            end_value=lr * min_lr_ratio,
        )
    if total_steps > 1:
        return optax.cosine_decay_schedule(
            init_value=lr,
            decay_steps=total_steps,
            alpha=min_lr_ratio,
        )
    return lr


def load_deck_csv(path: str | Path) -> list[int]:
    """Load a 60-card PTCG deck list (one integer card ID per line) from CSV/TXT."""
    deck_path = Path(path)
    cards: list[int] = []
    for raw_line in deck_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Support either single ID per line or comma-separated first column
        token = line.split(",")[0].strip()
        if token.lower() in ("card_id", "id"):
            continue
        cards.append(int(token))

    if len(cards) != 60:
        raise ValueError(f"Deck {deck_path} must contain exactly 60 cards, got {len(cards)}")
    return cards
