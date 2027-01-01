"""Experiment logging utilities (local JSONL + optional Comet.ml)."""

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

py_logger = logging.getLogger(__name__)


class BaseLogger:
    """Minimal experiment logger interface."""

    def log_params(self, params: dict[str, Any]) -> None:
        pass

    def log_metrics(self, metrics: dict[str, float], step: int, prefix: str = "") -> None:
        pass

    def close(self) -> None:
        pass


class LocalJsonlLogger(BaseLogger):
    """Writes run parameters and step/epoch metrics to JSONL in output_dir."""

    def __init__(self, output_dir: Path | str) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"

    def log_params(self, params: dict[str, Any]) -> None:
        (self.output_dir / "run_params.json").write_text(
            json.dumps(params, indent=2, default=str), encoding="utf-8"
        )

    def log_metrics(self, metrics: dict[str, float], step: int, prefix: str = "") -> None:
        record: dict[str, Any] = {"step": int(step), "split": prefix or "train"}
        for k, v in metrics.items():
            record[k] = float(v)
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


class CometExperimentLogger(LocalJsonlLogger):
    """Local JSONL logger mirrored to Comet.ml (lazy import)."""

    def __init__(
        self,
        output_dir: Path | str,
        project_name: str = "ptcg",
        workspace: str | None = None,
        run_name: str | None = None,
        offline: bool = False,
    ) -> None:
        super().__init__(output_dir=output_dir)
        import comet_ml

        if offline:
            self.experiment = comet_ml.OfflineExperiment(
                project_name=project_name,
                workspace=workspace,
                offline_directory=str(self.output_dir / "comet_offline"),
            )
        else:
            self.experiment = comet_ml.Experiment(
                project_name=project_name,
                workspace=workspace,
            )
        if run_name:
            self.experiment.set_name(run_name)

    def log_params(self, params: dict[str, Any]) -> None:
        super().log_params(params)
        self.experiment.log_parameters(params)

    def log_metrics(self, metrics: dict[str, float], step: int, prefix: str = "") -> None:
        super().log_metrics(metrics, step=step, prefix=prefix)
        self.experiment.log_metrics(metrics, step=step, prefix=prefix or None)

    def close(self) -> None:
        self.experiment.end()
        py_logger.info("Closed Comet experiment logger.")


def build_logger(
    logger_cfg: Mapping[str, Any],
    output_dir: Path | str,
    run_name: str | None = None,
) -> BaseLogger:
    """Instantiate LocalJsonlLogger or CometExperimentLogger from Hydra config."""
    logger_type = str(logger_cfg.get("type", "local")).lower()
    if logger_type == "comet":
        return CometExperimentLogger(
            output_dir=output_dir,
            project_name=str(logger_cfg.get("project_name", "ptcg")),
            workspace=logger_cfg.get("workspace"),
            run_name=run_name,
            offline=bool(logger_cfg.get("offline", False)),
        )
    return LocalJsonlLogger(output_dir=output_dir)
