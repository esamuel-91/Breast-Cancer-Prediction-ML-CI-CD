"""Failure-safe MLflow helpers.

MLflow is optional: if it is not installed or no tracking server is
reachable, every helper becomes a no-op so training and serving continue.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.breast_cancer_prediction.logger import get_logger

logger = get_logger(__name__)

try:  # pragma: no cover - depends on environment
    import mlflow

    _MLFLOW_AVAILABLE = True
except Exception:  # noqa: BLE001 - any import failure disables tracking
    mlflow = None  # type: ignore[assignment]
    _MLFLOW_AVAILABLE = False


@contextmanager
def mlflow_run(run_name: str) -> Iterator[bool]:
    """Start a nested MLflow run if possible; yield whether tracking is on."""
    if not _MLFLOW_AVAILABLE:
        yield False
        return
    try:
        with mlflow.start_run(run_name=run_name, nested=True):
            yield True
    except Exception as exc:  # noqa: BLE001 - tracking must never break work
        logger.warning("MLflow unavailable (%s); continuing without tracking", exc)
        yield False


def log_params(params: dict[str, Any]) -> None:
    """Log parameters to MLflow, ignoring failures."""
    if not _MLFLOW_AVAILABLE:
        return
    try:
        mlflow.log_params({k: str(v) for k, v in params.items()})
    except Exception:  # noqa: BLE001
        pass


def log_metrics(metrics: dict[str, float]) -> None:
    """Log numeric metrics to MLflow, ignoring failures."""
    if not _MLFLOW_AVAILABLE:
        return
    try:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    except Exception:  # noqa: BLE001
        pass


def log_artifact(path: Path) -> None:
    """Log a file artifact to MLflow, ignoring failures."""
    if not _MLFLOW_AVAILABLE or not Path(path).exists():
        return
    try:
        mlflow.log_artifact(str(path))
    except Exception:  # noqa: BLE001
        pass
