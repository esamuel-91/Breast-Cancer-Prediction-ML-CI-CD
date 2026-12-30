import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    app.config["DEBUG"] = False
    with app.test_client() as test_client:
        yield test_client


def test_homepage(client):
    response = client.get("/")
    assert response.status_code == 200


def test_prediction_form(client):
    response = client.get("/predict")
    assert response.status_code == 200


# A real malignant-case sample from the Wisconsin Breast Cancer dataset.
# Field names match the Flask form / app.py exactly.
MALIGNANT_SAMPLE = {
    "radius_mean": 17.99,
    "texture_mean": 10.38,
    "perimeter_mean": 122.8,
    "area_mean": 1001,
    "smoothness_mean": 0.1184,
    "compactness_mean": 0.2776,
    "concavity_mean": 0.3001,
    "concave_points_mean": 0.1471,
    "symmetry_mean": 0.2419,
    "fractal_dimension_mean": 0.07871,
    "radius_se": 1.095,
    "texture_se": 0.9053,
    "perimeter_se": 8.589,
    "area_se": 153.4,
    "smoothness_se": 0.006399,
    "compactness_se": 0.04904,
    "concavity_se": 0.05373,
    "concave_points_se": 0.01587,
    "symmetry_se": 0.03003,
    "fractal_dimension_se": 0.006193,
    "radius_worst": 25.38,
    "texture_worst": 17.33,
    "perimeter_worst": 184.6,
    "area_worst": 2019,
    "smoothness_worst": 0.1622,
    "compactness_worst": 0.6656,
    "concavity_worst": 0.7119,
    "concave_points_worst": 0.2654,
    "symmetry_worst": 0.4601,
    "fractal_dimension_worst": 0.1189,
}


def test_prediction_endpoint(client):
    response = client.post("/predict", data=MALIGNANT_SAMPLE)
    assert response.status_code == 200


def test_invalid_input_handling(client):
    bad_data = dict(MALIGNANT_SAMPLE)
    bad_data["radius_mean"] = "not-a-number"
    response = client.post("/predict", data=bad_data)
    assert response.status_code >= 400
