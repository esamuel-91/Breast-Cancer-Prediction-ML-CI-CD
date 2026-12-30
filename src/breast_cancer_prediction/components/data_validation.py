"""Data validation: schema, dtype, missing-rate and target checks."""

import sys
from typing import Any

import pandas as pd

from src.breast_cancer_prediction.entity.config_entity import DataValidationConfig
from src.breast_cancer_prediction.exception import BreastCancerException
from src.breast_cancer_prediction.logger import get_logger
from src.breast_cancer_prediction.utils.common import save_json
from src.breast_cancer_prediction.utils.mlflow_utils import (
    log_artifact,
    log_params,
    mlflow_run,
)

logger = get_logger(__name__)


class DataValidation:
    """Validates ingested train/test data against the schema."""

    def __init__(self, config: DataValidationConfig) -> None:
        self.config = config

    def _check_frame(self, df: pd.DataFrame, name: str) -> dict[str, Any]:
        expected = [*self.config.features, self.config.target_column]
        missing_cols = [c for c in expected if c not in df.columns]
        extra_cols = [c for c in df.columns if c not in expected]
        non_numeric: list[str] = []
        missing_rates: dict[str, float] = {}
        for feature in self.config.features:
            if feature not in df.columns:
                continue
            coerced = pd.to_numeric(df[feature], errors="coerce")
            if coerced.isna().sum() > df[feature].isna().sum():
                non_numeric.append(feature)
            missing_rates[feature] = float(df[feature].isna().mean())
        max_missing = max(missing_rates.values(), default=0.0)
        target_values = (
            sorted(df[self.config.target_column].dropna().unique().tolist())
            if self.config.target_column in df.columns
            else []
        )
        invalid_target = [
            v for v in target_values if v not in self.config.target_values
        ]
        passed = (
            not missing_cols
            and not non_numeric
            and not invalid_target
            and max_missing <= self.config.missing_rate_threshold
        )
        return {
            "dataset": name,
            "rows": int(len(df)),
            "missing_columns": missing_cols,
            "extra_columns": extra_cols,
            "non_numeric_columns": non_numeric,
            "max_missing_rate": max_missing,
            "target_values": target_values,
            "invalid_target_values": invalid_target,
            "passed": bool(passed),
        }

    def initiate(self) -> dict[str, Any]:
        """Run validation, write status JSON, raise if validation fails."""
        try:
            with mlflow_run("data_validation"):
                train = pd.read_csv(self.config.train_path)
                test = pd.read_csv(self.config.test_path)
                results = [
                    self._check_frame(train, "train"),
                    self._check_frame(test, "test"),
                ]
                status = {
                    "passed": all(r["passed"] for r in results),
                    "missing_rate_threshold": self.config.missing_rate_threshold,
                    "datasets": results,
                }
                save_json(self.config.status_path, status)
                log_params({"validation_passed": status["passed"]})
                log_artifact(self.config.status_path)
                logger.info("Validation passed: %s", status["passed"])
                if not status["passed"]:
                    raise ValueError(f"Data validation failed: {status}")
                return status
        except Exception as exc:
            raise BreastCancerException(exc, sys) from exc
