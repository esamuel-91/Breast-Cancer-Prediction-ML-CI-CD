# Breast Cancer Prediction — ML with CI/CD

An end-to-end machine learning web application that predicts whether a breast tumour is **malignant or benign** from cell-nucleus measurements computed from a digitised fine-needle aspirate (FNA) image. The project includes a modular training pipeline, a **Flask** prediction app, automated tests (**Pytest**, runnable through **Tox**), a **Docker** image, and a **GitHub Actions CI/CD pipeline** that lints, tests, and publishes the image to DockerHub. Experiments and artifacts are tracked with **MLflow**.

> ⚠️ **Disclaimer:** This is a portfolio / educational ML project. It is **not** a medical device and must not be used for clinical diagnosis. Always consult a qualified medical professional.

## Problem Statement

Early, accurate classification of breast masses supports faster clinical follow-up. This project learns from the Wisconsin Breast Cancer Diagnostic dataset — 30 numeric features describing cell nuclei in FNA images — to classify tumours as malignant (`M`) or benign (`B`).

- **Target variable:** `diagnosis` (M = malignant, B = benign)
- **Task type:** Binary classification
- **Model selection metric:** ROC-AUC on the test set (threshold-independent ranking quality, important when false negatives are costly)

## Dataset & Features

Each record contains 10 nucleus characteristics, each summarised three ways — **mean**, **standard error (SE)**, and **worst** (mean of the three largest values) — giving 30 numeric features:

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

The `id` and empty `Unnamed: 32` columns are dropped during ingestion.

## ML Pipeline

```
Dataset CSV ──► Data Ingestion ──► Data Transformation ──► Model Trainer ──► Best Model (model.pkl)
                     │                      │                      │
                stratified split      median impute +         4 classifiers compared
                80:20 train/test      standard scale          by test ROC-AUC
                                                                      │
Flask App ◄── Prediction Pipeline ◄── preprocessor.pkl ◄──────────────┘
```

### 1. Data ingestion (`src/components/data_ingestion.py`)
Loads the dataset, drops `id` and `Unnamed: 32`, and performs a **stratified 80:20 train/test split** (`random_state=42`) so the malignant/benign ratio is preserved in both sets.

### 2. Data transformation (`src/components/data_transformation.py`)
All 30 features are numeric, so the preprocessing pipeline is:
- **Median imputation** for any missing values
- **Standard scaling** (`StandardScaler`) — essential for distance/margin-based models like SVC and Logistic Regression
- **Target** (`diagnosis`) → `LabelEncoder`

The fitted preprocessor is saved to `artifacts/preprocessor.pkl` so inference applies exactly the same transformation as training.

### 3. Model trainer (`src/components/model_trainer.py`)
Trains and compares four classifiers:

| Model | Notes |
|---|---|
| Logistic Regression | Linear baseline |
| SVC | RBF kernel, `C=1.2`, probability estimates enabled |
| Decision Tree | Interpretable tree model |
| Random Forest | Ensemble of decision trees |

Each model is evaluated on the test set; the best by **ROC-AUC** is selected automatically and saved to `artifacts/model.pkl`, with scores and artifacts logged to MLflow.

### 4. Prediction pipeline (`src/pipeline/prediction_pipeline.py`)
Loads the saved preprocessor and model, transforms the 30 form inputs through the training-time pipeline, and returns the malignant/benign prediction rendered by the Flask app.

## Web Application

| Route | Method | Description |
|---|---|---|
| `/` | GET | Home page |
| `/predict` | GET | Prediction form (30 feature inputs) |
| `/predict` | POST | Runs the prediction pipeline and shows the result |

## Project Structure

```
Breast-Cancer-Prediction-ML-CI-CD/
├── .github/workflows/
│   └── cicd.yml               # GitHub Actions: lint → test → Docker build & push
├── artifacts/                 # raw/train/test data, model.pkl, preprocessor.pkl
├── notebook/
│   ├── EDA.ipynb              # Exploratory data analysis
│   ├── model_training.ipynb   # Model experimentation
│   └── data/                  # Dataset CSV
├── src/
│   ├── components/            # data_ingestion, data_transformation, model_trainer
│   ├── pipeline/              # training_pipeline, prediction_pipeline
│   ├── exception.py           # Custom exception handling
│   ├── logger.py              # Logging setup
│   └── utils.py               # Model evaluation & object persistence helpers
├── templates/                 # index.html, form.html, result.html
├── app.py                     # Flask application
├── test_app.py                # Pytest suite for the web app
├── tox.ini                    # Tox test environments
├── Dockerfile                 # Docker image definition
├── pyproject.toml             # Project metadata and dependencies (uv)
└── requirements.txt
```

## Testing

Run the test suite directly:

```bash
uv run pytest test_app.py -v
```

Or through [Tox](https://tox.wiki/), which creates an isolated environment with the test dependencies:

```bash
pip install tox
tox
```

The suite covers the home page, the prediction form, a successful end-to-end prediction with a real malignant-case sample, and invalid-input handling.

## CI/CD Pipeline

GitHub Actions (`.github/workflows/cicd.yml`) runs on every push and pull request to `main`:

1. **Build & test** — checks out the code (with Git LFS), installs Python 3.13 and dependencies with `uv`, runs **Ruff** linting, then the **Pytest** suite.
2. **Deploy image** — on pushes to `main` only, after tests pass: pulls LFS files, builds the Docker image, and pushes it to DockerHub as `<username>/breast-cancer-predictor:latest`.

DockerHub credentials are supplied through GitHub Actions secrets (`DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`).

## Getting Started

### Prerequisites

- Python 3.13
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### Run locally

```bash
git clone https://github.com/esamuel-91/Breast-Cancer-Prediction-ML-CI-CD.git
cd Breast-Cancer-Prediction-ML-CI-CD
uv sync
uv run app.py
```

Or with pip:

```bash
pip install -r requirements.txt
python app.py
```

Then open the local URL printed in the terminal and use the prediction form.

### Retrain the model

```bash
uv run src/pipeline/training_pipeline.py
```

### Run with Docker

```bash
docker build -t breast-cancer-predictor .
docker run -p 5000:5000 breast-cancer-predictor
```

Then open http://localhost:5000. The image installs only the runtime dependencies and serves the app with Gunicorn.

## Tech Stack

- **ML:** scikit-learn (Logistic Regression, SVC, Decision Tree, Random Forest), Pandas, NumPy
- **Web:** Flask, Jinja2 templates, Gunicorn
- **MLOps / DevOps:** MLflow, Docker, GitHub Actions CI/CD, DockerHub, Git LFS
- **Testing / quality:** Pytest, Tox, Ruff, Pylint, Mypy
- **EDA:** Matplotlib, Seaborn, Jupyter

## Roadmap

- [ ] Hyperparameter tuning for the best model (e.g. Optuna / GridSearchCV)
- [ ] Publish final metrics (accuracy, precision, recall, F1, ROC-AUC, confusion matrix)
- [ ] Add SHAP explanations for individual predictions
- [ ] Add a JSON prediction API alongside the web form
- [ ] Deploy the published Docker image to a cloud host

## Author

**Egglisten Samuel** — Machine Learning Engineer / Data Scientist, Delhi NCR, India.

## License

This project is licensed under the [MIT License](LICENSE).
