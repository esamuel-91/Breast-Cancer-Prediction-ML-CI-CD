"""Model evaluation pipeline stage."""

from src.breast_cancer_prediction.components.model_evaluation import ModelEvaluation
from src.breast_cancer_prediction.config.configuration import ConfigurationManager
from src.breast_cancer_prediction.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluationPipeline:
    """Runs the model evaluation stage end to end."""

    def main(self):
        """Execute the stage and return its result."""
        config = ConfigurationManager().get_model_evaluation_config()
        return ModelEvaluation(config).initiate()


if __name__ == "__main__":
    logger.info(">>>>>> Stage: Model evaluation started <<<<<<")
    ModelEvaluationPipeline().main()
    logger.info(">>>>>> Stage: Model evaluation completed <<<<<<")
