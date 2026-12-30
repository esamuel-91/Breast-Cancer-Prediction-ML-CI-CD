"""Model trainer: compares classifiers and selects the best by ROC-AUC."""

import sys
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from src.breast_cancer_prediction.entity.config_entity import ModelTrainerConfig
from src.breast_cancer_prediction.exception import BreastCancerException
from src.breast_cancer_prediction.logger import get_logger
from src.breast_cancer_prediction.utils.common import save_json, save_object
from src.breast_cancer_prediction.utils.mlflow_utils import (
    log_artifact,
    log_metrics,
    log_params,
    mlflow_run,
)

logger = get_logger(__name__)


def _positive_scores(model: Any, x: np.ndarray) -> np.ndarray:
    """Return scores for the positive (malignant=1) class."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


class ModelTrainer:
    """Trains candidate models and persists the ROC-AUC winner."""

    def __init__(self, config: ModelTrainerConfig) -> None:
        self.config = config

    def _candidate_models(self) -> dict[str, Any]:
        params = self.config.model_params
        seed = self.config.random_state
        return {
            "LogisticRegression": LogisticRegression(
                random_state=seed, **params.get("logistic_regression", {})
            ),
            "SVC": SVC(random_state=seed, **params.get("svc", {})),
            "RandomForestClassifier": RandomForestClassifier(
                random_state=seed, **params.get("random_forest", {})
            ),
            "GradientBoostingClassifier": GradientBoostingClassifier(
                random_state=seed, **params.get("gradient_boosting", {})
            ),
        }

    def initiate(self) -> dict[str, Any]:
        """Train all candidates; save and report the best model."""
        try:
            with mlflow_run("model_trainer"):
                train_arr = np.load(self.config.train_arr_path)
                test_arr = np.load(self.config.test_arr_path)
                x_train, y_train = train_arr[:, :-1], train_arr[:, -1]
                x_test, y_test = test_arr[:, :-1], test_arr[:, -1]
                report: dict[str, dict[str, float]] = {}
                fitted: dict[str, Any] = {}
                for name, model in self._candidate_models().items():
                    model.fit(x_train, y_train)
                    auc = float(
                        roc_auc_score(y_test, _positive_scores(model, x_test))
                    )
                    report[name] = {"roc_auc": auc}
                    fitted[name] = model
                    logger.info("%s test ROC-AUC: %.4f", name, auc)
                best_name = max(report, key=lambda n: report[n]["roc_auc"])
                best_model = fitted[best_name]
                save_object(self.config.model_path, best_model)
                result = {
                    "best_model": best_name,
                    "best_roc_auc": report[best_name]["roc_auc"],
                    "models": report,
                }
                save_json(self.config.report_path, result)
                log_params({"best_model": best_name})
                log_metrics({
                    f"{name}_roc_auc": vals["roc_auc"]
                    for name, vals in report.items()
                })
                log_artifact(self.config.model_path)
                log_artifact(self.config.report_path)
                logger.info("Best model: %s", best_name)
                return result
        except Exception as exc:
            raise BreastCancerException(exc, sys) from exc
