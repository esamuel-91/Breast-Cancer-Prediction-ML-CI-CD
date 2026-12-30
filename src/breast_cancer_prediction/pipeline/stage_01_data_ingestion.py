"""Data ingestion pipeline stage."""

from src.breast_cancer_prediction.components.data_ingestion import DataIngestion
from src.breast_cancer_prediction.config.configuration import ConfigurationManager
from src.breast_cancer_prediction.logger import get_logger

logger = get_logger(__name__)


class DataIngestionPipeline:
    """Runs the data ingestion stage end to end."""

    def main(self):
        """Execute the stage and return its result."""
        config = ConfigurationManager().get_data_ingestion_config()
        return DataIngestion(config).initiate()


if __name__ == "__main__":
    logger.info(">>>>>> Stage: Data ingestion started <<<<<<")
    DataIngestionPipeline().main()
    logger.info(">>>>>> Stage: Data ingestion completed <<<<<<")
