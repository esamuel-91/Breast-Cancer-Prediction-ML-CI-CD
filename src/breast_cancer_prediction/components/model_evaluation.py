"""Model evaluation: full metric suite with a configurable threshold gate."""

import sys
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.breast_cancer_prediction.entity.config_entity import (
    ModelEvaluationConfig,
)
from src.breast_cancer_prediction.exception import BreastCancerException
from src.breast_cancer_prediction.logger import get_logger
from src.breast_cancer_prediction.utils.common import load_object, save_json
from src.breast_cancer_prediction.utils.mlflow_utils import (
    log_artifact,
    log_metrics,
    log_params,
    mlflow_run,
)

logger = get_logger(__name__)


class ModelEvaluation:
    """Evaluates the trained model on the held-out test set.

    Positive class is malignant (label-encoded M=1), so precision/recall/F1
    describe malignant-case detection.
    """

    def __init__(self, config: ModelEvaluationConfig) -> None:
        self.config = config

    def initiate(self) -> dict[str, Any]:
        """Compute metrics, write metrics.json, apply the threshold gate."""
        try:
            with mlflow_run("model_evaluation"):
                test_arr = np.load(self.config.test_arr_path)
                x_test, y_test = test_arr[:, :-1], test_arr[:, -1]
                model = load_object(self.config.model_path)
                y_pred = model.predict(x_test)
                if hasattr(model, "predict_proba"):
                    y_score = model.predict_proba(x_test)[:, 1]
                else:
                    y_score = model.decision_function(x_test)
                metrics: dict[str, Any] = {
                    "accuracy": float(accuracy_score(y_test, y_pred)),
                    "precision": float(
                        precision_score(y_test, y_pred, pos_label=1, zero_division=0)
                    ),
                    "recall": float(
                        recall_score(y_test, y_pred, pos_label=1, zero_division=0)
                    ),
                    "f1": float(
                        f1_score(y_test, y_pred, pos_label=1, zero_division=0)
                    ),
                    "roc_auc": float(roc_auc_score(y_test, y_score)),
                    "confusion_matrix": confusion_matrix(
                        y_test, y_pred
                    ).tolist(),
                    "positive_class": "malignant",
                    "threshold_metric": self.config.metric_name,
                    "threshold": self.config.threshold,
                }
                gate_value = float(metrics[self.config.metric_name])
                metrics["passed_threshold"] = bool(
                    gate_value >= self.config.threshold
                )
                save_json(self.config.metrics_path, metrics)
                log_metrics({
                    k: metrics[k]
                    for k in ("accuracy", "precision", "recall", "f1", "roc_auc")
                })
                log_params({
                    "threshold_metric": self.config.metric_name,
                    "threshold": self.config.threshold,
                    "passed_threshold": metrics["passed_threshold"],
                })
                log_artifact(self.config.metrics_path)
                logger.info("Evaluation metrics: %s", metrics)
                if not metrics["passed_threshold"]:
                    logger.warning(
                        "Model below threshold: %s=%.4f < %.4f",
                        self.config.metric_name, gate_value, self.config.threshold,
                    )
                return metrics
        except Exception as exc:
            raise BreastCancerException(exc, sys) from exc
