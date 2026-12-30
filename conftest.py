"""Shared pytest fixtures.

Trains the pipeline once per session when model artifacts are absent,
so tests pass on a fresh checkout (CI) where binary artifacts are not
committed to the repository.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session", autouse=True)
def trained_artifacts():
    """Ensure artifacts/model.pkl and preprocessor.pkl exist before tests."""
    root = os.path.dirname(os.path.abspath(__file__))
    model = os.path.join(root, "artifacts", "model.pkl")
    preprocessor = os.path.join(root, "artifacts", "preprocessor.pkl")
    if not (os.path.exists(model) and os.path.exists(preprocessor)):
        from src.breast_cancer_prediction.pipeline.training_pipeline import (
            run_pipeline,
        )

        run_pipeline()
