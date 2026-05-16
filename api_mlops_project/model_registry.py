import json
import os
from typing import Dict, Optional

from sklearn.pipeline import Pipeline

from api_mlops_project.pipeline_utils import PipelineCreator


class ModelNotFoundError(Exception):
    pass


class InvalidConfigError(Exception):
    pass


class PredictionError(Exception):
    pass


class ModelRegistry:
    _instance = None
    _models: Dict[str, Dict] = {}
    _default_model_name: str = 'default'

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize_default_models()
        return cls._instance

    def _initialize_default_models(self) -> None:
        default_config_path = 'artifacts/pipeline.jsonc'
        if os.path.exists(default_config_path):
            try:
                self.register_model(
                    model_name=self._default_model_name,
                    config_path=default_config_path,
                    is_default=True,
                )
            except Exception:
                pass

    def register_model(
        self,
        model_name: str,
        config_path: str,
        description: Optional[str] = None,
        is_default: bool = False,
    ) -> None:
        if not os.path.exists(config_path):
            raise InvalidConfigError(
                f"Config file not found: {config_path}"
            )

        try:
            with open(config_path, 'rb') as f:
                config = json.load(f)
        except json.JSONDecodeError as e:
            raise InvalidConfigError(
                f"Invalid JSON in config file {config_path}: {str(e)}"
            ) from e

        if 'steps' not in config:
            raise InvalidConfigError(
                f"Config missing 'steps' key: {config_path}"
            )

        if 'model' not in config['steps']:
            raise InvalidConfigError(
                f"Config missing 'model' step: {config_path}"
            )

        model_path = config['steps']['model']
        if not os.path.exists(model_path):
            raise InvalidConfigError(
                f"Model artifact not found: {model_path}"
            )

        try:
            pipeline = PipelineCreator.create_pipeline_from_file(config_path)
        except Exception as e:
            raise InvalidConfigError(
                f"Failed to create pipeline from {config_path}: {str(e)}"
            ) from e

        self._models[model_name] = {
            'config_path': config_path,
            'config': config,
            'pipeline': pipeline,
            'description': description or '',
        }

        if is_default:
            self._default_model_name = model_name

    def unregister_model(self, model_name: str) -> None:
        if model_name == self._default_model_name:
            raise ValueError(
                "Cannot unregister the default model. Set a new default first."
            )
        if model_name in self._models:
            del self._models[model_name]

    def get_pipeline(self, model_name: Optional[str] = None) -> Pipeline:
        name = model_name or self._default_model_name
        if name not in self._models:
            raise ModelNotFoundError(
                f"Model '{name}' not found. Available models: {list(self._models.keys())}"
            )
        return self._models[name]['pipeline']

    def get_config(self, model_name: Optional[str] = None) -> Dict:
        name = model_name or self._default_model_name
        if name not in self._models:
            raise ModelNotFoundError(
                f"Model '{name}' not found. Available models: {list(self._models.keys())}"
            )
        return self._models[name]['config']

    def list_models(self) -> Dict[str, Dict]:
        return {
            name: {
                'description': info['description'],
                'config_path': info['config_path'],
                'is_default': name == self._default_model_name,
            }
            for name, info in self._models.items()
        }

    def set_default_model(self, model_name: str) -> None:
        if model_name not in self._models:
            raise ModelNotFoundError(
                f"Model '{model_name}' not found. Available models: {list(self._models.keys())}"
            )
        self._default_model_name = model_name

    def get_default_model_name(self) -> str:
        return self._default_model_name

    def model_exists(self, model_name: str) -> bool:
        return model_name in self._models
