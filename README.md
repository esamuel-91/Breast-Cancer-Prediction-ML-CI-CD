# Breast Cancer Prediction — ML with CI/CD

An end-to-end, industry-structured machine learning system that predicts whether a breast tumour is **malignant or benign** from cell-nucleus measurements computed from a digitised fine-needle aspirate (FNA) image. It features a config-driven, five-stage training pipeline (ingestion → validation → transformation → training → evaluation), a **Flask** prediction app with input validation and a health endpoint, automated tests (**Pytest** / **Tox**), a **Docker** image, and a **GitHub Actions CI/CD pipeline**. Experiments are tracked with **MLflow** when available, without ever blocking training or serving.

> ⚠️ **Disclaimer:** This is a portfolio / educational ML project. It is **not** a medical device and must not be used for clinical diagnosis. Always consult a qualified medical professional.

## Problem Statement

Given 30 numeric features describing cell nuclei in FNA images, classify a breast mass as malignant (`M`) or benign (`B`).

- **Target variable:** `diagnosis` (M = malignant, B = benign)
- **Task type:** Binary classification
- **Model selection metric:** ROC-AUC (threshold-independent ranking quality; false negatives are costly in this domain)
- **Evaluation gate:** ROC-AUC ≥ 0.90 (configurable in `config/params.yaml`)

## Dataset & Features

Wisconsin Breast Cancer Diagnostic dataset (569 records). If `notebook/data/breast_cancer.csv` or `artifacts/data_ingestion/raw.csv` exists it is used; otherwise the pipeline falls back to `sklearn.datasets.load_breast_cancer`, mapping sklearn names (e.g. `mean radius`) to the schema names below and target `0 → M`, `1 → B`. `id` / `Unnamed` columns are dropped when present.

Each of 10 nucleus characteristics is summarised as **mean**, **standard error (`_se`)**, and **worst**:

| Characteristic | Mean | SE | Worst |
|---|---|---|---|
| Radius | `radius_mean` | `radius_se` | `radius_worst` |
| Texture | `texture_mean` | `texture_se` | `texture_worst` |
| Perimeter | `perimeter_mean` | `perimeter_se` | `perimeter_worst` |
| Area | `area_mean` | `area_se` | `area_worst` |
| Smoothness | `smoothness_mean` | `smoothness_se` | `smoothness_worst` |
| Compactness | `compactness_mean` | `compactness_se` | `compactness_worst` |
| Concavity | `concavity_mean` | `concavity_se` | `concavity_worst` |
| Concave points | `concave_points_mean` | `concave_points_se` | `concave_points_worst` |
| Symmetry | `symmetry_mean` | `symmetry_se` | `symmetry_worst` |
| Fractal dimension | `fractal_dimension_mean` | `fractal_dimension_se` | `fractal_dimension_worst` |

The canonical feature list, target and dtypes live in `config/schema.yaml`.

## Architecture

```
CSV / sklearn ─► Ingestion ─► Validation ─► Transformation ─► Trainer ─► Evaluation
                    │             │               │              │            │
               stratified    schema/dtype/   median impute    4 models,    metrics.json
               80:20 split   missing checks  + StandardScaler best ROC-AUC + threshold gate
                                                                      │
Flask App ◄── Prediction Pipeline ◄── artifacts/preprocessor.pkl ◄────┘
                                          artifacts/model.pkl
```

### Pipeline stages

1. **Data ingestion** — loads CSV or sklearn fallback, drops ID columns and duplicates, stratified **80:20** split (`random_state=42`) → `artifacts/data_ingestion/{raw,train,test}.csv`.
2. **Data validation** — checks columns against the schema, numeric dtypes, missing-rate threshold, and target values → `artifacts/data_validation/status.json`; fails the pipeline on violation.
3. **Data transformation** — median imputation + `StandardScaler` via `ColumnTransformer`; target label-encoded (B=0, M=1) → `artifacts/preprocessor.pkl`, transformed `.npy` arrays.
4. **Model trainer** — compares **Logistic Regression, SVC (RBF, probability), Random Forest, Gradient Boosting**; selects the best by test ROC-AUC → `artifacts/model.pkl` + `artifacts/model_trainer/report.json`.
5. **Model evaluation** — accuracy, precision, recall, F1, ROC-AUC and confusion matrix (positive class = malignant) → `artifacts/model_evaluation/metrics.json`, with the configurable threshold gate.

All paths are in `config/config.yaml`; all hyperparameters in `config/params.yaml`. Nothing is hard-coded in components: a `ConfigurationManager` builds typed, frozen dataclass configs per stage. MLflow logging is wrapped so a missing tracking server never breaks training or serving.

## Project Structure

```
.
├── config/
│   ├── config.yaml            # Artifact paths
│   ├── params.yaml            # Split, preprocessing, model params, threshold
│   └── schema.yaml            # 30 features, target, dtypes
├── src/breast_cancer_prediction/
│   ├── constants/             # Paths, feature list
│   ├── exception/             # Custom exception with file/line context
│   ├── logger/                # Console + rotating-file logging
│   ├── entity/                # Frozen dataclass stage configs
│   ├── config/                # ConfigurationManager (YAML -> typed configs)
│   ├── utils/                 # YAML/JSON/joblib helpers, safe MLflow helpers
│   ├── components/            # ingestion, validation, transformation,
│   │                          # trainer, evaluation
│   └── pipeline/              # stage_01..stage_05, training CLI,
│                              # prediction pipeline (CustomData + predictor)
├── src/                       # Legacy import shims (deprecated)
├── templates/                 # index.html, form.html (30 fields), result.html
├── tests/                     # test_app.py, test_config.py
├── test_app.py                # Root entry point for existing CI
├── app.py                     # Flask app (/, /health, /predict)
├── Dockerfile / DockerFile    # Docker image (DockerFile = legacy CI name)
├── tox.ini                    # Tox test environment
├── pyproject.toml             # uv project + Ruff/pytest config
└── requirements.txt
```

## Setup

### With uv (recommended)

```bash
git clone https://github.com/esamuel-91/Breast-Cancer-Prediction-ML-CI-CD.git
cd Breast-Cancer-Prediction-ML-CI-CD
uv sync
```

### With pip

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python ≥ 3.11.

## Train

```bash
# Full pipeline (all five stages)
uv run python -m src.breast_cancer_prediction.pipeline.training_pipeline

# A single stage
uv run python -m src.breast_cancer_prediction.pipeline.training_pipeline trainer
```

Stage names: `data_ingestion`, `data_validation`, `data_transformation`, `model_trainer`, `model_evaluation` (aliases: `ingestion`, `validation`, `transformation`, `trainer`, `evaluation`).

## Run the app

```bash
uv run app.py            # or: python app.py
```

Open http://localhost:5000 — home page at `/`, prediction form at `/predict`, health check at `/health` (JSON: service status + model availability). Port is configurable via the `PORT` environment variable; debug mode only with `FLASK_DEBUG=1`. Invalid numeric input returns HTTP 400 with a clear error.

## Tests

```bash
uv run pytest tests test_app.py -v
# or, in an isolated environment:
pip install tox && tox
```

Coverage includes the home page, health endpoint, prediction form, an end-to-end prediction with a real malignant-case sample, invalid-input handling (400), and config/schema consistency (30 features across schema, constants and `CustomData`).

## Docker

```bash
docker build -f DockerFile -t breast-cancer-predictor .
docker run -p 5000:5000 breast-cancer-predictor
```

Open http://localhost:5000. The image (Python 3.11 slim) installs runtime dependencies only and serves via Gunicorn on `0.0.0.0:5000`. `DockerFile` is an identical copy kept for the existing CI workflow's legacy filename.

## CI/CD

GitHub Actions (`.github/workflows/cicd.yml`) runs on pushes and pull requests to `main`:

1. **Build & test** — checkout with Git LFS, Python 3.13 via `uv`, Ruff linting, Pytest suite.
2. **Deploy image** — on pushes to `main` after tests pass: build the Docker image and push to DockerHub as `<username>/breast-cancer-predictor:latest` (credentials via `DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN` secrets).

## Tech Stack

- **ML:** scikit-learn (Logistic Regression, SVC, Random Forest, Gradient Boosting), Pandas, NumPy, joblib
- **Web:** Flask, Jinja2, Gunicorn
- **MLOps / DevOps:** MLflow (optional, failure-safe), Docker, GitHub Actions CI/CD, DockerHub
- **Quality:** Pytest, Tox, Ruff
- **Config:** YAML (`config.yaml`, `params.yaml`, `schema.yaml`) with typed dataclasses

## Roadmap

- [ ] Hyperparameter tuning (Optuna) with cross-validation
- [ ] SHAP explanations for individual predictions
- [ ] JSON prediction API alongside the web form
- [ ] Model registry / versioned artifact promotion
- [ ] Deploy the published Docker image to a cloud host

## Author

**Egglisten Samuel** — Machine Learning Engineer / Data Scientist, Delhi NCR, India.

## License

This project is licensed under the [MIT License](LICENSE).
