"""Prediction pipeline: load artifacts and predict malignant vs benign."""

import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import pandas as pd

from src.breast_cancer_prediction.constants import FEATURES, PROJECT_ROOT
from src.breast_cancer_prediction.exception import BreastCancerException
from src.breast_cancer_prediction.logger import get_logger
from src.breast_cancer_prediction.utils.common import load_object

logger = get_logger(__name__)

MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.pkl"
PREPROCESSOR_PATH = PROJECT_ROOT / "artifacts" / "preprocessor.pkl"


@dataclass
class CustomData:
    """The 30 numeric input features for one prediction."""

    radius_mean: float
    texture_mean: float
    perimeter_mean: float
    area_mean: float
    smoothness_mean: float
    compactness_mean: float
    concavity_mean: float
    concave_points_mean: float
    symmetry_mean: float
    fractal_dimension_mean: float
    radius_se: float
    texture_se: float
    perimeter_se: float
    area_se: float
    smoothness_se: float
    compactness_se: float
    concavity_se: float
    concave_points_se: float
    symmetry_se: float
    fractal_dimension_se: float
    radius_worst: float
    texture_worst: float
    perimeter_worst: float
    area_worst: float
    smoothness_worst: float
    compactness_worst: float
    concavity_worst: float
    concave_points_worst: float
    symmetry_worst: float
    fractal_dimension_worst: float

    @classmethod
    def field_names(cls) -> list[str]:
        """Return the 30 feature names in schema order."""
        return [f.name for f in fields(cls)]

    def to_dataframe(self) -> pd.DataFrame:
        """Return the input as a one-row DataFrame in schema order."""
        return pd.DataFrame(
            {name: [getattr(self, name)] for name in FEATURES}
        )

    # Backwards-compatible alias
    def gather_data_as_dataframe(self) -> pd.DataFrame:
        """Alias for to_dataframe()."""
        return self.to_dataframe()


class PredictionPipeline:
    """Loads preprocessor + model artifacts and serves predictions.

    Label encoding from training: B (benign) = 0, M (malignant) = 1.
    """

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        preprocessor_path: Path = PREPROCESSOR_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)

    @property
    def artifacts_available(self) -> bool:
        """Whether both model artifacts exist on disk."""
        return self.model_path.exists() and self.preprocessor_path.exists()

    def predict(self, features: pd.DataFrame) -> dict[str, Any]:
        """Predict diagnosis for a one-row feature DataFrame.

        Returns a dict with diagnosis ('M'/'B'), label
        ('Malignant'/'Benign') and probability_malignant when the
        model supports predict_proba (otherwise None).
        """
        try:
            preprocessor = load_object(self.preprocessor_path)
            model = load_object(self.model_path)
            transformed = preprocessor.transform(features[FEATURES])
            prediction = int(model.predict(transformed)[0])
            probability: float | None = None
            if hasattr(model, "predict_proba"):
                probability = float(model.predict_proba(transformed)[0][1])
            result = {
                "diagnosis": "M" if prediction == 1 else "B",
                "label": "Malignant" if prediction == 1 else "Benign",
                "probability_malignant": probability,
            }
            logger.info("Prediction: %s", result)
            return result
        except Exception as exc:
            raise BreastCancerException(exc, sys) from exc
