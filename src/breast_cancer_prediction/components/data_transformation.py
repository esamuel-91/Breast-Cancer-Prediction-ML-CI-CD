"""Data transformation: median imputation + standard scaling."""

import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.breast_cancer_prediction.entity.config_entity import (
    DataTransformationConfig,
)
from src.breast_cancer_prediction.exception import BreastCancerException
from src.breast_cancer_prediction.logger import get_logger
from src.breast_cancer_prediction.utils.common import save_object
from src.breast_cancer_prediction.utils.mlflow_utils import (
    log_artifact,
    log_params,
    mlflow_run,
)

logger = get_logger(__name__)


class DataTransformation:
    """Builds the preprocessing pipeline and transformed arrays."""

    def __init__(self, config: DataTransformationConfig) -> None:
        self.config = config

    def get_preprocessor(self) -> ColumnTransformer:
        """Return the numeric preprocessing ColumnTransformer."""
        numeric_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy=self.config.numeric_imputer)),
            ("scaler", StandardScaler()),
        ])
        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, list(self.config.features)),
            ],
            remainder="drop",
        )

    def initiate(self) -> tuple[np.ndarray, np.ndarray]:
        """Transform train/test data; return (train_arr, test_arr).

        The target is label-encoded (B=0, M=1) and appended as the
        final column of each array.
        """
        try:
            with mlflow_run("data_transformation"):
                train = pd.read_csv(self.config.train_path)
                test = pd.read_csv(self.config.test_path)
                features = list(self.config.features)
                encoder = LabelEncoder()
                y_train = encoder.fit_transform(train[self.config.target_column])
                y_test = encoder.transform(test[self.config.target_column])
                preprocessor = self.get_preprocessor()
                x_train = preprocessor.fit_transform(train[features])
                x_test = preprocessor.transform(test[features])
                train_arr = np.c_[x_train, y_train]
                test_arr = np.c_[x_test, y_test]
                save_object(self.config.preprocessor_path, preprocessor)
                self.config.train_arr_path.parent.mkdir(
                    parents=True, exist_ok=True
                )
                np.save(self.config.train_arr_path, train_arr)
                np.save(self.config.test_arr_path, test_arr)
                logger.info(
                    "Transformed train %s, test %s; classes %s",
                    train_arr.shape, test_arr.shape, list(encoder.classes_),
                )
                log_params({
                    "numeric_imputer": self.config.numeric_imputer,
                    "scaler": self.config.scaler,
                    "label_classes": ",".join(encoder.classes_),
                })
                log_artifact(self.config.preprocessor_path)
                return train_arr, test_arr
        except Exception as exc:
            raise BreastCancerException(exc, sys) from exc
