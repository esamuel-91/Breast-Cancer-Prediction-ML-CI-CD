# Breast Cancer Prediction using Machine Learning

A machine-learning application that predicts whether a breast tumour is **malignant** or **benign** from diagnostic cell-nuclei measurements in the Wisconsin Breast Cancer Diagnostic Dataset.

## Overview

Early, accurate classification supports faster clinical review. This project compares multiple classifiers, evaluates them with metrics that matter for medical screening — especially recall for malignant cases — and serves predictions through a web application.

## Features

- Data cleaning, label encoding, and exploratory data analysis
- Feature-correlation and distribution analysis
- Comparison of Logistic Regression, Random Forest, and SVM classifiers
- Evaluation with accuracy, precision, recall, and F1-score
- Modular `src/` pipeline with experiment tracking artifacts
- Flask web interface with Docker-ready structure and application tests

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Flask · Docker

## Project Structure

```text
├── app.py                  # Web application
├── src/                    # ML pipeline components
├── notebook/               # EDA and model experiments
├── templates/              # Web interface templates
├── artifacts/              # Trained model artifacts
├── mlruns/                 # Experiment tracking runs
├── test_app.py             # Application tests
├── DockerFile
└── pyproject.toml
```

## Run Locally

```bash
git clone https://github.com/esamuel-91/Breast-Cancer-Prediction-ML-CI-CD.git
cd Breast-Cancer-Prediction-ML-CI-CD
python app.py
```

Then open the local address shown in the terminal to submit diagnostic measurements and view the prediction.

> Note: This is a portfolio machine-learning project, not a medical device. Predictions must not be used for clinical diagnosis.

## Author

**Egglisten Samuel** — Machine Learning Engineer & Data Scientist, Delhi NCR
