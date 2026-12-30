"""ConfigurationManager: builds typed stage configs from YAML files."""

from pathlib import Path

from src.breast_cancer_prediction.constants import (
    CONFIG_FILE_PATH,
    PARAMS_FILE_PATH,
    PROJECT_ROOT,
    SCHEMA_FILE_PATH,
)
from src.breast_cancer_prediction.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelEvaluationConfig,
    ModelTrainerConfig,
)
from src.breast_cancer_prediction.utils.common import create_directories, read_yaml


def _path(value: str) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(value)
    return p if p.is_absolute() else PROJECT_ROOT / p


class ConfigurationManager:
    """Loads config/params/schema YAMLs and vends stage configurations."""

    def __init__(
        self,
        config_path: Path = CONFIG_FILE_PATH,
        params_path: Path = PARAMS_FILE_PATH,
        schema_path: Path = SCHEMA_FILE_PATH,
    ) -> None:
        self.config = read_yaml(config_path)
        self.params = read_yaml(params_path)
        self.schema = read_yaml(schema_path)
        self.features: tuple[str, ...] = tuple(self.schema["features"])
        self.target_column: str = self.schema["target_column"]
        create_directories([_path(self.config["artifacts_root"])])

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        """Build the data-ingestion configuration."""
        cfg = self.config["data_ingestion"]
        params = self.params["ingestion"]
        create_directories([_path(cfg["root_dir"])])
        return DataIngestionConfig(
            root_dir=_path(cfg["root_dir"]),
            source_candidates=tuple(_path(p) for p in cfg["source_candidates"]),
            raw_path=_path(cfg["raw_path"]),
            train_path=_path(cfg["train_path"]),
            test_path=_path(cfg["test_path"]),
            test_size=float(params["test_size"]),
            random_state=int(params["random_state"]),
            stratify=bool(params["stratify"]),
            features=self.features,
            target_column=self.target_column,
        )

    def get_data_validation_config(self) -> DataValidationConfig:
        """Build the data-validation configuration."""
        cfg = self.config["data_validation"]
        ingestion = self.config["data_ingestion"]
        create_directories([_path(cfg["root_dir"])])
        return DataValidationConfig(
            root_dir=_path(cfg["root_dir"]),
            train_path=_path(ingestion["train_path"]),
            test_path=_path(ingestion["test_path"]),
            status_path=_path(cfg["status_path"]),
            features=self.features,
            target_column=self.target_column,
            target_values=tuple(self.schema["target_values"]),
            missing_rate_threshold=float(
                self.params["validation"]["missing_rate_threshold"]
            ),
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        """Build the data-transformation configuration."""
        cfg = self.config["data_transformation"]
        ingestion = self.config["data_ingestion"]
        create_directories([_path(cfg["root_dir"])])
        return DataTransformationConfig(
            root_dir=_path(cfg["root_dir"]),
            train_path=_path(ingestion["train_path"]),
            test_path=_path(ingestion["test_path"]),
            preprocessor_path=_path(cfg["preprocessor_path"]),
            train_arr_path=_path(cfg["train_arr_path"]),
            test_arr_path=_path(cfg["test_arr_path"]),
            features=self.features,
            target_column=self.target_column,
            numeric_imputer=str(self.params["transformation"]["numeric_imputer"]),
            scaler=str(self.params["transformation"]["scaler"]),
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        """Build the model-trainer configuration."""
        cfg = self.config["model_trainer"]
        transformation = self.config["data_transformation"]
        create_directories([_path(cfg["root_dir"])])
        model_params = dict(self.params["model_params"])
        return ModelTrainerConfig(
            root_dir=_path(cfg["root_dir"]),
            train_arr_path=_path(transformation["train_arr_path"]),
            test_arr_path=_path(transformation["test_arr_path"]),
            model_path=_path(cfg["model_path"]),
            report_path=_path(cfg["report_path"]),
            model_params=model_params,
            random_state=int(model_params.get("random_state", 42)),
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        """Build the model-evaluation configuration."""
        cfg = self.config["model_evaluation"]
        transformation = self.config["data_transformation"]
        trainer = self.config["model_trainer"]
        create_directories([_path(cfg["root_dir"])])
        return ModelEvaluationConfig(
            root_dir=_path(cfg["root_dir"]),
            test_arr_path=_path(transformation["test_arr_path"]),
            model_path=_path(trainer["model_path"]),
            metrics_path=_path(cfg["metrics_path"]),
            metric_name=str(self.params["evaluation"]["metric_name"]),
            threshold=float(self.params["evaluation"]["threshold"]),
        )
