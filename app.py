"""Flask web app for breast cancer prediction.

Educational/portfolio project only — not a medical device.
"""

import os

from flask import Flask, jsonify, render_template, request

from src.breast_cancer_prediction.constants import FEATURES
from src.breast_cancer_prediction.logger import get_logger
from src.breast_cancer_prediction.pipeline.prediction_pipeline import (
    CustomData,
    PredictionPipeline,
)

logger = get_logger(__name__)

app = Flask(__name__)
application = app
pipeline = PredictionPipeline()


@app.route("/")
def homepage():
    """Render the home page."""
    return render_template("index.html")


@app.route("/health")
def health():
    """Health check: service status and model artifact availability."""
    return jsonify(
        status="ok",
        model_available=pipeline.artifacts_available,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Render the prediction form (GET) or run a prediction (POST)."""
    if request.method == "GET":
        return render_template("form.html", features=FEATURES, error=None)

    values: dict[str, float] = {}
    for field in FEATURES:
        raw = request.form.get(field)
        try:
            values[field] = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            logger.warning("Invalid numeric input for %s: %r", field, raw)
            return (
                render_template(
                    "form.html",
                    features=FEATURES,
                    error=f"Invalid input: '{field}' must be a number.",
                ),
                400,
            )

    try:
        data = CustomData(**values)
        result = pipeline.predict(data.to_dataframe())
    except Exception:  # noqa: BLE001 - return a safe error page
        logger.exception("Prediction failed")
        return (
            render_template(
                "form.html",
                features=FEATURES,
                error="Prediction failed. Please try again.",
            ),
            500,
        )

    probability = result["probability_malignant"]
    return render_template(
        "result.html",
        label=result["label"],
        diagnosis=result["diagnosis"],
        probability=(
            f"{probability:.1%}" if probability is not None else "not available"
        ),
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
