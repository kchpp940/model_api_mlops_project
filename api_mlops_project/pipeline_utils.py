import json
import os
import pickle
import re
from typing import Any, Optional, Tuple

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    QuantileTransformer,
    StandardScaler,
)


class PipelineCreator:

    """
    A utility class for creating scikit-learn pipelines from configuration files.

    This class provides a mechanism to build scikit-learn pipelines based on
    configurations specified in a JSONC formatted file. The configuration file
    details the sequence of preprocessing steps and model settings for the pipeline.

    Supported preprocessing steps include:
    - Polynomial feature generation
    - Quantile transformation
    - Polynomial feature generation
    - Standard scaling
    The final model used in the pipeline is loaded from a pickle file specified in the configuration.

    Raises:
        ValueError: If an unknown step is encountered in the configuration.

    Returns:
        Pipeline: A scikit-learn pipeline based on the provided configuration.

    Usage:
        pipeline = PipelineCreator.create_pipeline_from_file('path_to_config.jsonc')
    """

    @staticmethod
    def _parse_jsonc(file_path: str) -> dict:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        content = re.sub(r'//.*$', '', content, flags=re.MULTILINE)
        content = re.sub(r'/\*.*?\*/', '', content, flags=re.DOTALL)
        return json.loads(content)

    @staticmethod
    def _resolve_relative_path(
        relative_path: str, base_dir: Optional[str] = None
    ) -> str:
        if os.path.isabs(relative_path):
            return relative_path

        if base_dir is not None:
            base_relative_path = os.path.normpath(
                os.path.join(base_dir, relative_path)
            )
            if os.path.exists(base_relative_path):
                return base_relative_path

        cwd_relative_path = os.path.normpath(
            os.path.join(os.getcwd(), relative_path)
        )
        if os.path.exists(cwd_relative_path):
            return cwd_relative_path

        if base_dir is not None:
            return os.path.normpath(os.path.join(base_dir, relative_path))
        return cwd_relative_path

    @staticmethod
    def _is_transformer_fitted(transformer: Any) -> bool:
        if hasattr(transformer, '__sklearn_is_fitted__'):
            try:
                return transformer.__sklearn_is_fitted__()
            except Exception:
                pass

        if hasattr(transformer, 'fit') and hasattr(transformer, 'transform'):
            fitted_attrs = []
            for attr in transformer.__dict__:
                if attr.endswith('_') and not attr.startswith('_'):
                    fitted_attrs.append(attr)
            return len(fitted_attrs) > 0

        return False

    @staticmethod
    def _is_pipeline_fitted(pipeline: Pipeline) -> bool:
        for _, step in pipeline.steps:
            if not PipelineCreator._is_transformer_fitted(step):
                return False
        return True

    @staticmethod
    def _load_trained_pipeline(
        config: dict, resolve_base_dir: str
    ) -> Optional[Pipeline]:
        pipeline_path = config.get('pipeline_path')
        if pipeline_path is not None:
            abs_path = PipelineCreator._resolve_relative_path(pipeline_path, resolve_base_dir)
            with open(abs_path, 'rb') as f:
                return pickle.load(f)
        return None

    @staticmethod
    def _build_pipeline_from_steps(
        config: dict, resolve_base_dir: str
    ) -> Pipeline:
        pipeline_steps = []
        for step_name, step_params in config['steps'].items():
            if step_name == 'expand_features':
                step = (
                    'expand_features',
                    PolynomialFeatures(
                        degree=step_params['PolynomialFeatures']['degree']
                    ),
                )
            elif step_name == 'qtransf':
                step = (
                    'qtransf',
                    QuantileTransformer(
                        output_distribution=step_params['QuantileTransformer'][
                            'output_distribution'
                        ]
                    ),
                )
            elif step_name == 'poly_feature':
                step = (
                    'poly_feature',
                    PolynomialFeatures(
                        degree=step_params['PolynomialFeatures']['degree']
                    ),
                )
            elif step_name == 'stdscaler':
                step = (
                    'stdscaler',
                    StandardScaler(
                        with_mean=step_params['StandardScaler']['with_mean'],
                        with_std=step_params['StandardScaler']['with_std'],
                    ),
                )
            elif step_name == 'model':
                model_path = PipelineCreator._resolve_relative_path(
                    step_params, resolve_base_dir
                )
                with open(model_path, 'rb') as file:
                    model = pickle.load(file)
                step = ('model', model)
            else:
                raise ValueError(f'Unknown step: {step_name}')

            pipeline_steps.append(step)

        return Pipeline(pipeline_steps)

    @staticmethod
    def create_pipeline_from_file(
        jsonc_file_path: str, base_dir: Optional[str] = None
    ) -> Pipeline:
        """
        Create a scikit-learn pipeline from a configuration file.

        Supports two configuration modes:
        1. 'pipeline_path': Load a complete trained pipeline pickle file (recommended)
        2. 'steps': Build pipeline from individual step configurations.

        When using 'steps' mode, the preprocessing steps are newly instantiated from configuration and are NOT fitted. If the model is loaded separately, the preprocessing steps are NOT fitted. This will raise an error if the pipeline is not fitted.

        Args:
            jsonc_file_path (str): Path to the JSONC file containing the pipeline configuration.
            base_dir (Optional[str]): Base directory for resolving relative paths in the config.
                If not provided, paths are resolved relative to the current working directory.

        Raises:
            ValueError: If an unknown step is encountered in the configuration, or if
                the pipeline is not fitted when using 'steps' mode.
            FileNotFoundError: If the configuration file or model file is not found.

        Returns:
            Pipeline: A scikit-learn pipeline constructed based on the provided configuration.
        """
        abs_config_path = os.path.abspath(jsonc_file_path)
        config = PipelineCreator._parse_jsonc(abs_config_path)

        resolve_base_dir = base_dir or os.getcwd()

        trained_pipeline = PipelineCreator._load_trained_pipeline(config, resolve_base_dir)
        if trained_pipeline is not None:
            return trained_pipeline

        if 'steps' not in config:
            raise ValueError(
                "Configuration must contain either 'pipeline_path' or 'steps' key"
            )

        pipeline = PipelineCreator._build_pipeline_from_steps(config, resolve_base_dir)

        feature_pipeline = PipelineCreator.create_partial_pipeline(pipeline)
        if len(feature_pipeline.steps) > 0 and not PipelineCreator._is_pipeline_fitted(feature_pipeline):
            raise ValueError(
                "The preprocessing steps in the pipeline are not fitted. "
                "When using 'steps' configuration mode, you must either: "
                "1. Use 'pipeline_path' pointing to a complete trained pipeline pickle file, "
                "or ensure the preprocessing steps are already fitted. "
                "The current artifact only contains the model without fitted preprocessing steps."
            )

        return pipeline

    @staticmethod
    def create_partial_pipeline(pipeline: Pipeline) -> Pipeline:
        model_step_idx = PipelineCreator.find_model_step_index(pipeline)
        if model_step_idx is not None:
            return Pipeline(pipeline.steps[:model_step_idx])
        return pipeline

    @staticmethod
    def find_model_step_index(pipeline: Pipeline) -> Optional[int]:
        for idx, (step_name, _) in enumerate(pipeline.steps):
            if step_name == 'model':
                return idx
        return None

    @staticmethod
    def get_model_step(pipeline: Pipeline) -> Optional[Tuple[str, object]]:
        for step_name, step_transformer in pipeline.steps:
            if step_name == 'model':
                return (step_name, step_transformer)
        return None

    @staticmethod
    def fit_feature_pipeline(pipeline: Pipeline, data) -> Pipeline:
        feature_pipeline = PipelineCreator.create_partial_pipeline(pipeline)
        feature_pipeline.fit(data)
        return feature_pipeline
