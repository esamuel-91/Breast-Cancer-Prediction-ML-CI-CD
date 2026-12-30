"""Typed, immutable configuration entities for each pipeline stage."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataIngestionConfig:
    """Configuration for data ingestion."""

    root_dir: Path
    source_candidates: tuple[Path, ...]
    raw_path: Path
    train_path: Path
    test_path: Path
    test_size: float
    random_state: int
    stratify: bool
    features: tuple[str, ...]
    target_column: str


@dataclass(frozen=True)
class DataValidationConfig:
    """Configuration for data validation."""

    root_dir: Path
    train_path: Path
    test_path: Path
    status_path: Path
    features: tuple[str, ...]
    target_column: str
    target_values: tuple[str, ...]
    missing_rate_threshold: float


@dataclass(frozen=True)
class DataTransformationConfig:
    """Configuration for data transformation."""

    root_dir: Path
    train_path: Path
    test_path: Path
    preprocessor_path: Path
    train_arr_path: Path
    test_arr_path: Path
    features: tuple[str, ...]
    target_column: str
    numeric_imputer: str
    scaler: str


@dataclass(frozen=True)
class ModelTrainerConfig:
    """Configuration for model training."""

    root_dir: Path
    train_arr_path: Path
    test_arr_path: Path
    model_path: Path
    report_path: Path
    model_params: dict[str, Any]
    random_state: int


@dataclass(frozen=True)
class ModelEvaluationConfig:
    """Configuration for model evaluation."""

    root_dir: Path
    test_arr_path: Path
    model_path: Path
    metrics_path: Path
    metric_name: str
    threshold: float
