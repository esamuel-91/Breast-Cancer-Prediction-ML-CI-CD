"""Data ingestion: load source data and create stratified train/test splits."""

import sys

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.breast_cancer_prediction.entity.config_entity import DataIngestionConfig
from src.breast_cancer_prediction.exception import BreastCancerException
from src.breast_cancer_prediction.logger import get_logger
from src.breast_cancer_prediction.utils.mlflow_utils import (
    log_artifact,
    log_metrics,
    log_params,
    mlflow_run,
)

logger = get_logger(__name__)

_BASE_FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness", "compactness",
    "concavity", "concave_points", "symmetry", "fractal_dimension",
]


def _sklearn_feature_map() -> dict[str, str]:
    """Map sklearn's feature names to the radius_mean style schema names."""
    mapping: dict[str, str] = {}
    for base in _BASE_FEATURES:
        sklearn_base = base.replace("_", " ")
        mapping[f"mean {sklearn_base}"] = f"{base}_mean"
        mapping[f"{sklearn_base} error"] = f"{base}_se"
        mapping[f"worst {sklearn_base}"] = f"{base}_worst"
    return mapping


class DataIngestion:
    """Loads the dataset from CSV if present, else from sklearn."""

    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config

    def _load_source(self) -> pd.DataFrame:
        for candidate in self.config.source_candidates:
            if candidate.exists():
                logger.info("Loading dataset from %s", candidate)
                return pd.read_csv(candidate)
        logger.info("No local CSV found; using sklearn load_breast_cancer")
        bunch = load_breast_cancer(as_frame=True)
        df = bunch.frame.rename(columns=_sklearn_feature_map())
        # sklearn target: 0 = malignant, 1 = benign
        df[self.config.target_column] = df["target"].map({0: "M", 1: "B"})
        return df.drop(columns=["target"])

    def initiate(self) -> tuple[str, str]:
        """Run ingestion; return (train_path, test_path) as strings."""
        try:
            with mlflow_run("data_ingestion"):
                df = self._load_source()
                drop_cols = [
                    c for c in df.columns
                    if c == "id" or c.startswith("Unnamed")
                ]
                df = df.drop(columns=drop_cols).drop_duplicates()
                keep = [*self.config.features, self.config.target_column]
                df = df[keep]
                self.config.raw_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(self.config.raw_path, index=False)
                stratify = (
                    df[self.config.target_column] if self.config.stratify else None
                )
                train, test = train_test_split(
                    df,
                    test_size=self.config.test_size,
                    random_state=self.config.random_state,
                    stratify=stratify,
                )
                train.to_csv(self.config.train_path, index=False)
                test.to_csv(self.config.test_path, index=False)
                logger.info(
                    "Ingested %d rows -> train %d, test %d",
                    len(df), len(train), len(test),
                )
                log_params({
                    "test_size": self.config.test_size,
                    "random_state": self.config.random_state,
                    "stratify": self.config.stratify,
                })
                log_metrics({
                    "rows_total": float(len(df)),
                    "rows_train": float(len(train)),
                    "rows_test": float(len(test)),
                })
                log_artifact(self.config.raw_path)
                return str(self.config.train_path), str(self.config.test_path)
        except Exception as exc:
            raise BreastCancerException(exc, sys) from exc
