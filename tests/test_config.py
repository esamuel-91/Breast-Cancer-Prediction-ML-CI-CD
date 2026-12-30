"""Tests for configuration loading and schema consistency."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.breast_cancer_prediction.config.configuration import (  # noqa: E402
    ConfigurationManager,
)
from src.breast_cancer_prediction.constants import FEATURES  # noqa: E402
from src.breast_cancer_prediction.pipeline.prediction_pipeline import (  # noqa: E402
    CustomData,
)


def test_schema_has_30_features():
    """Schema, constants and CustomData agree on the 30 features."""
    manager = ConfigurationManager()
    assert len(manager.features) == 30
    assert list(manager.features) == FEATURES
    assert CustomData.field_names() == FEATURES
    assert manager.target_column == "diagnosis"


def test_stage_configs_build():
    """Every stage configuration can be constructed from the YAMLs."""
    manager = ConfigurationManager()
    assert manager.get_data_ingestion_config().test_size == 0.20
    assert manager.get_data_validation_config().target_values == ("M", "B")
    assert manager.get_data_transformation_config().numeric_imputer == "median"
    assert manager.get_model_trainer_config().random_state == 42
    evaluation = manager.get_model_evaluation_config()
    assert evaluation.metric_name == "roc_auc"
    assert 0 < evaluation.threshold <= 1
