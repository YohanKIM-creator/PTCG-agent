"""Orbax checkpoint serialization and inference-only parameter export."""

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import jax
import orbax.checkpoint as ocp


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def extract_inference_params(params: dict[str, Any]) -> dict[str, Any]:
    """Strip training-only branches (belief_head, priv_critic) for 2-vCPU deployment."""
    return {
        k: v for k, v in params.items() if k not in ("belief_head", "priv_critic")
    }


def save_checkpoint(
    ckpt_dir: Path | str,
    params: Any,
    config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Save Flax parameters with Orbax StandardCheckpointer plus JSON config/metrics."""
    target_dir = Path(ckpt_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    params_dir = target_dir / "params"

    checkpointer = ocp.StandardCheckpointer()
    try:
        checkpointer.save(params_dir, params, force=True)
        checkpointer.wait_until_finished()
    finally:
        checkpointer.close()

    if config is not None:
        (target_dir / "config.json").write_text(
            json.dumps(_to_jsonable(config), indent=2), encoding="utf-8"
        )
    if metrics is not None:
        (target_dir / "metrics.json").write_text(
            json.dumps(_to_jsonable(metrics), indent=2), encoding="utf-8"
        )
    return target_dir


def load_checkpoint(
    ckpt_dir: Path | str,
    abstract_params: Any = None,
    *,
    inference_only: bool = False,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Restore Flax parameters and optional JSON config/metrics from a checkpoint dir."""
    target_dir = Path(ckpt_dir).resolve()
    params_dir = target_dir / "params"

    checkpointer = ocp.StandardCheckpointer()
    try:
        if abstract_params is None or inference_only:
            params = checkpointer.restore(params_dir)
        else:
            target_struct = jax.tree_util.tree_map(
                lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype)
                if hasattr(x, "shape") and hasattr(x, "dtype")
                else x,
                abstract_params,
            )
            params = checkpointer.restore(params_dir, target=target_struct)
    finally:
        checkpointer.close()

    if inference_only and isinstance(params, dict):
        params = extract_inference_params(params)

    config: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    cfg_path = target_dir / "config.json"
    metrics_path = target_dir / "metrics.json"
    if cfg_path.exists():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return params, config, metrics
