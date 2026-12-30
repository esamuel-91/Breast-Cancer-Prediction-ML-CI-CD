"""Tests for the Flask application."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app  # noqa: E402
from src.breast_cancer_prediction.pipeline.prediction_pipeline import (  # noqa: E402
    PredictionPipeline,
)

# A real malignant-case sample from the Wisconsin Breast Cancer dataset.
MALIGNANT_SAMPLE = {
    "radius_mean": 17.99, "texture_mean": 10.38, "perimeter_mean": 122.8,
    "area_mean": 1001, "smoothness_mean": 0.1184, "compactness_mean": 0.2776,
    "concavity_mean": 0.3001, "concave_points_mean": 0.1471,
    "symmetry_mean": 0.2419, "fractal_dimension_mean": 0.07871,
    "radius_se": 1.095, "texture_se": 0.9053, "perimeter_se": 8.589,
    "area_se": 153.4, "smoothness_se": 0.006399, "compactness_se": 0.04904,
    "concavity_se": 0.05373, "concave_points_se": 0.01587,
    "symmetry_se": 0.03003, "fractal_dimension_se": 0.006193,
    "radius_worst": 25.38, "texture_worst": 17.33, "perimeter_worst": 184.6,
    "area_worst": 2019, "smoothness_worst": 0.1622,
    "compactness_worst": 0.6656, "concavity_worst": 0.7119,
    "concave_points_worst": 0.2654, "symmetry_worst": 0.4601,
    "fractal_dimension_worst": 0.1189,
}


@pytest.fixture
def client():
    """Flask test client."""
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_homepage(client):
    """Home page renders."""
    assert client.get("/").status_code == 200


def test_health(client):
    """Health endpoint returns JSON status."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_prediction_form(client):
    """Prediction form renders with all fields."""
    response = client.get("/predict")
    assert response.status_code == 200
    assert b"radius_mean" in response.data
    assert b"fractal_dimension_worst" in response.data


@pytest.mark.skipif(
    not PredictionPipeline().artifacts_available,
    reason="Model artifacts not trained yet",
)
def test_prediction_endpoint(client):
    """Valid malignant sample returns a prediction result."""
    response = client.post("/predict", data=MALIGNANT_SAMPLE)
    assert response.status_code == 200
    assert b"Malignant" in response.data or b"Benign" in response.data


def test_invalid_input_returns_400(client):
    """Non-numeric input is rejected with HTTP 400."""
    bad = dict(MALIGNANT_SAMPLE)
    bad["radius_mean"] = "not-a-number"
    assert client.post("/predict", data=bad).status_code == 400
