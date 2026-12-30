"""Data transformation pipeline stage."""

from src.breast_cancer_prediction.components.data_transformation import (
    DataTransformation,
)
from src.breast_cancer_prediction.config.configuration import ConfigurationManager
from src.breast_cancer_prediction.logger import get_logger

logger = get_logger(__name__)


class DataTransformationPipeline:
    """Runs the data transformation stage end to end."""

    def main(self):
        """Execute the stage and return its result."""
        config = ConfigurationManager().get_data_transformation_config()
        return DataTransformation(config).initiate()


if __name__ == "__main__":
    logger.info(">>>>>> Stage: Data transformation started <<<<<<")
    DataTransformationPipeline().main()
    logger.info(">>>>>> Stage: Data transformation completed <<<<<<")
