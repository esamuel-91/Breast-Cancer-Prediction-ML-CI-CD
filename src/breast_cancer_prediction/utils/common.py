"""Common file/YAML/JSON/pickle helpers."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import yaml

from src.breast_cancer_prediction.exception import BreastCancerException
from src.breast_cancer_prediction.logger import get_logger

logger = get_logger(__name__)


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file into a dict; raise a clear error if missing/empty."""
    try:
        with open(path, encoding="utf-8") as fh:
            content = yaml.safe_load(fh)
        if not isinstance(content, dict) or not content:
            raise ValueError(f"YAML file is empty or invalid: {path}")
        return content
    except Exception as exc:
        raise BreastCancerException(exc, sys) from exc


def create_directories(paths: list[Path]) -> None:
    """Create directories (including parents) if they do not exist."""
    for path in paths:
        os.makedirs(path, exist_ok=True)
        logger.info("Directory ready: %s", path)


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Save a dict as pretty-printed JSON, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file into a dict."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_object(path: Path, obj: Any) -> None:
    """Persist an object with joblib, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Saved object: %s", path)


def load_object(path: Path) -> Any:
    """Load a joblib-persisted object."""
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")
    return joblib.load(path)
