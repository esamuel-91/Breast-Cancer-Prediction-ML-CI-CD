"""Data validation pipeline stage."""

from src.breast_cancer_prediction.components.data_validation import DataValidation
from src.breast_cancer_prediction.config.configuration import ConfigurationManager
from src.breast_cancer_prediction.logger import get_logger

logger = get_logger(__name__)


class DataValidationPipeline:
    """Runs the data validation stage end to end."""

    def main(self):
        """Execute the stage and return its result."""
        config = ConfigurationManager().get_data_validation_config()
        return DataValidation(config).initiate()


if __name__ == "__main__":
    logger.info(">>>>>> Stage: Data validation started <<<<<<")
    DataValidationPipeline().main()
    logger.info(">>>>>> Stage: Data validation completed <<<<<<")
