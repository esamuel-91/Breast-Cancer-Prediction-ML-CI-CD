"""Training pipeline CLI: run all stages or a single named stage.

Usage:
    python -m src.breast_cancer_prediction.pipeline.training_pipeline
    python -m src.breast_cancer_prediction.pipeline.training_pipeline trainer
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # Allow running as a plain script file.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.breast_cancer_prediction.logger import get_logger
from src.breast_cancer_prediction.pipeline.stage_01_data_ingestion import (
    DataIngestionPipeline,
)
from src.breast_cancer_prediction.pipeline.stage_02_data_validation import (
    DataValidationPipeline,
)
from src.breast_cancer_prediction.pipeline.stage_03_data_transformation import (
    DataTransformationPipeline,
)
from src.breast_cancer_prediction.pipeline.stage_04_model_trainer import (
    ModelTrainerPipeline,
)
from src.breast_cancer_prediction.pipeline.stage_05_model_evaluation import (
    ModelEvaluationPipeline,
)

logger = get_logger(__name__)

STAGES: dict[str, Callable[[], Any]] = {
    "data_ingestion": lambda: DataIngestionPipeline().main(),
    "data_validation": lambda: DataValidationPipeline().main(),
    "data_transformation": lambda: DataTransformationPipeline().main(),
    "model_trainer": lambda: ModelTrainerPipeline().main(),
    "model_evaluation": lambda: ModelEvaluationPipeline().main(),
}
# Short aliases accepted on the CLI
ALIASES = {
    "ingestion": "data_ingestion",
    "validation": "data_validation",
    "transformation": "data_transformation",
    "trainer": "model_trainer",
    "evaluation": "model_evaluation",
}


def run_pipeline(stage: str = "all") -> dict[str, Any]:
    """Run the full pipeline or one stage; return per-stage results."""
    stage = ALIASES.get(stage, stage)
    if stage == "all":
        results: dict[str, Any] = {}
        for name, runner in STAGES.items():
            logger.info(">>>>>> Stage: %s started <<<<<<", name)
            results[name] = runner()
            logger.info(">>>>>> Stage: %s completed <<<<<<", name)
        return results
    if stage not in STAGES:
        raise ValueError(
            f"Unknown stage '{stage}'. Choose from: all, {', '.join(STAGES)}"
        )
    logger.info(">>>>>> Stage: %s started <<<<<<", stage)
    result = STAGES[stage]()
    logger.info(">>>>>> Stage: %s completed <<<<<<", stage)
    return {stage: result}


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Breast cancer training pipeline")
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        help="Stage to run: all (default) or one of "
        + ", ".join([*STAGES, *ALIASES]),
    )
    args = parser.parse_args()
    run_pipeline(args.stage)


if __name__ == "__main__":
    main()
