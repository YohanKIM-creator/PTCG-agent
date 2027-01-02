"""Orbax & portable NumPy checkpoint serialization and inference-only parameter export."""

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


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


def _write_json_metadata(
    target_dir: Path,
    config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> None:
    if config is not None:
        (target_dir / "config.json").write_text(
            json.dumps(_to_jsonable(config), indent=2), encoding="utf-8"
        )
    if metrics is not None:
        (target_dir / "metrics.json").write_text(
            json.dumps(_to_jsonable(metrics), indent=2), encoding="utf-8"
        )


def save_checkpoint(
    ckpt_dir: Path | str,
    params: Any,
    config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Save Flax parameters with Orbax StandardCheckpointer plus JSON config/metrics."""
    import orbax.checkpoint as ocp

    target_dir = Path(ckpt_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    params_dir = target_dir / "params"

    checkpointer = ocp.StandardCheckpointer()
    try:
        checkpointer.save(params_dir, params, force=True)
        checkpointer.wait_until_finished()
    finally:
        checkpointer.close()

    _write_json_metadata(target_dir, config=config, metrics=metrics)
    return target_dir


def save_portable_checkpoint(
    ckpt_dir: Path | str,
    params: Any,
    config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    *,
    inference_only: bool = True,
) -> Path:
    """Save framework-agnostic NumPy `.npz` + `tree_paths.json` checkpoint (no Orbax needed)."""
    target_dir = Path(ckpt_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    export_params = (
        extract_inference_params(params)
        if inference_only and isinstance(params, dict)
        else params
    )
    leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(export_params)
    paths: list[list[str]] = []
    arrays: dict[str, np.ndarray] = {}
    for idx, (path, leaf) in enumerate(leaves_with_path):
        segs = [str(getattr(k, "key", k)) for k in path]
        paths.append(segs)
        arrays[f"a{idx}"] = np.asarray(jax.device_get(leaf))

    (target_dir / "tree_paths.json").write_text(json.dumps(paths), encoding="utf-8")
    np.savez(target_dir / "params.npz", **arrays)
    _write_json_metadata(target_dir, config=config, metrics=metrics)
    return target_dir


def load_checkpoint(
    ckpt_dir: Path | str,
    abstract_params: Any = None,
    *,
    inference_only: bool = False,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Restore Flax parameters from portable `.npz` or Orbax `params/` plus JSON metadata."""
    target_dir = Path(ckpt_dir).resolve()
    config: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    cfg_path = target_dir / "config.json"
    metrics_path = target_dir / "metrics.json"
    if cfg_path.exists():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    npz_path = target_dir / "params.npz"
    paths_path = target_dir / "tree_paths.json"
    if npz_path.exists() and paths_path.exists():
        tree_paths = json.loads(paths_path.read_text(encoding="utf-8"))
        params: dict[str, Any] = {}
        with np.load(npz_path, allow_pickle=False) as archive:
            for idx, key_path in enumerate(tree_paths):
                cur = params
                for seg in key_path[:-1]:
                    cur = cur.setdefault(seg, {})
                cur[key_path[-1]] = jnp.asarray(archive[f"a{idx}"])
        if inference_only and isinstance(params, dict):
            params = extract_inference_params(params)
        return params, config, metrics

    import orbax.checkpoint as ocp

    params_dir = target_dir / "params"
    sharding = jax.sharding.SingleDeviceSharding(jax.local_devices()[0])
    checkpointer = ocp.StandardCheckpointer()
    try:
        if abstract_params is None or inference_only:
            meta = checkpointer.metadata(params_dir)
            tree_meta = getattr(meta, "item_metadata", meta)
            target_struct = jax.tree_util.tree_map(
                lambda m: jax.ShapeDtypeStruct(m.shape, m.dtype, sharding=sharding)
                if hasattr(m, "shape") and hasattr(m, "dtype")
                else m,
                tree_meta,
            )
            params = checkpointer.restore(params_dir, target=target_struct)
        else:
            target_struct = jax.tree_util.tree_map(
                lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding)
                if hasattr(x, "shape") and hasattr(x, "dtype")
                else x,
                abstract_params,
            )
            params = checkpointer.restore(params_dir, target=target_struct)
    finally:
        checkpointer.close()

    if inference_only and isinstance(params, dict):
        params = extract_inference_params(params)

    return params, config, metrics
