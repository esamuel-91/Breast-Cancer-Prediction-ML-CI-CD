# Breast Cancer Prediction — Flask app image
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FLASK_APP=app.py \
    PORT=5000

# Install only runtime dependencies (training/EDA packages not needed)
RUN pip install --no-cache-dir \
    flask \
    pandas \
    numpy \
    scikit-learn \
    mlflow \
    pyyaml \
    gunicorn \
    joblib

# Copy application code, config, templates and trained artifacts
COPY app.py ./
COPY src ./src
COPY config ./config
COPY templates ./templates
# Train the model at image build time so the image always ships
# artifacts produced by the exact code/config in this commit.
RUN PYTHONPATH=src python -m breast_cancer_prediction.pipeline.training_pipeline

EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
