"""Deprecated shim: use src.breast_cancer_prediction.pipeline."""

from src.breast_cancer_prediction.pipeline.training_pipeline import (  # noqa: F401
    main,
    run_pipeline,
)

if __name__ == "__main__":
    main()
