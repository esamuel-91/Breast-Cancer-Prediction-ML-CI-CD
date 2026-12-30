# Breast Cancer Prediction — Flask app image
FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FLASK_APP=app.py

# Install only runtime dependencies (training/EDA packages are not needed to serve)
RUN pip install --no-cache-dir \
    flask \
    pandas \
    numpy \
    scikit-learn \
    mlflow \
    gunicorn

# Copy application code, templates and trained artifacts
COPY app.py ./
COPY src ./src
COPY templates ./templates
COPY artifacts ./artifacts

EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
