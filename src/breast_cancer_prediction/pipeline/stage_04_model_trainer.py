"""Model trainer pipeline stage."""

from src.breast_cancer_prediction.components.model_trainer import ModelTrainer
from src.breast_cancer_prediction.config.configuration import ConfigurationManager
from src.breast_cancer_prediction.logger import get_logger

logger = get_logger(__name__)


class ModelTrainerPipeline:
    """Runs the model trainer stage end to end."""

    def main(self):
        """Execute the stage and return its result."""
        config = ConfigurationManager().get_model_trainer_config()
        return ModelTrainer(config).initiate()


if __name__ == "__main__":
    logger.info(">>>>>> Stage: Model trainer started <<<<<<")
    ModelTrainerPipeline().main()
    logger.info(">>>>>> Stage: Model trainer completed <<<<<<")
