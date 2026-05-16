import json
import os
import pickle
from typing import Optional

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    QuantileTransformer,
    StandardScaler,
)


class PipelineCreationError(Exception):
    pass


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
        PipelineCreationError: If an error occurs during pipeline creation.

    Returns:
        Pipeline: A scikit-learn pipeline based on the provided configuration.

    Usage:
        pipeline = PipelineCreator.create_pipeline_from_file('path_to_config.jsonc')
    """

    _SUPPORTED_STEPS = {
        'expand_features',
        'qtransf',
        'poly_feature',
        'stdscaler',
        'model',
    }

    @staticmethod
    def create_pipeline_from_file(jsonc_file_path: str) -> Pipeline:
        """
        Create a scikit-learn pipeline from a configuration file.

        This function constructs a pipeline by reading a JSONC formatted configuration file.
        The configuration file specifies preprocessing steps and model settings in the order
        they should appear in the pipeline. Supported steps include dimension reduction, quantile
        transformation, polynomial feature generation, and standard scaling. The model is loaded
        from a pickle file specified in the configuration.

        Args:
            jsonc_file_path (str): Path to the JSONC file containing the pipeline configuration.

        Raises:
            PipelineCreationError: If an error occurs during pipeline creation.

        Returns:
            Pipeline: A scikit-learn pipeline constructed based on the provided configuration.
        """
        if not os.path.exists(jsonc_file_path):
            raise PipelineCreationError(
                f"Configuration file not found: {jsonc_file_path}"
            )

        try:
            with open(jsonc_file_path, 'rb') as json_file:
                config = json.load(json_file)
        except json.JSONDecodeError as e:
            raise PipelineCreationError(
                f"Invalid JSON in configuration file {jsonc_file_path}: {str(e)}"
            ) from e
        except Exception as e:
            raise PipelineCreationError(
                f"Failed to read configuration file {jsonc_file_path}: {str(e)}"
            ) from e

        if 'steps' not in config:
            raise PipelineCreationError(
                f"Configuration missing 'steps' key: {jsonc_file_path}"
            )

        if 'model' not in config['steps']:
            raise PipelineCreationError(
                f"Configuration must include a 'model' step: {jsonc_file_path}"
            )

        pipeline_steps = []
        for step_name, step_params in config['steps'].items():
            step = PipelineCreator._create_step(step_name, step_params)
            pipeline_steps.append(step)

        return Pipeline(pipeline_steps)

    @staticmethod
    def _create_step(step_name: str, step_params) -> tuple:
        if step_name == 'expand_features':
            return PipelineCreator._create_expand_features_step(step_params)
        elif step_name == 'qtransf':
            return PipelineCreator._create_qtransf_step(step_params)
        elif step_name == 'poly_feature':
            return PipelineCreator._create_poly_feature_step(step_params)
        elif step_name == 'stdscaler':
            return PipelineCreator._create_stdscaler_step(step_params)
        elif step_name == 'model':
            return PipelineCreator._create_model_step(step_params)
        else:
            raise PipelineCreationError(
                f"Unknown step: {step_name}. Supported steps: {sorted(PipelineCreator._SUPPORTED_STEPS)}"
            )

    @staticmethod
    def _create_expand_features_step(step_params) -> tuple:
        try:
            return (
                'expand_features',
                PolynomialFeatures(
                    degree=step_params['PolynomialFeatures']['degree']
                ),
            )
        except KeyError as e:
            raise PipelineCreationError(
                f"Invalid expand_features configuration: missing key {str(e)}"
            ) from e
        except Exception as e:
            raise PipelineCreationError(
                f"Failed to create expand_features step: {str(e)}"
            ) from e

    @staticmethod
    def _create_qtransf_step(step_params) -> tuple:
        try:
            return (
                'qtransf',
                QuantileTransformer(
                    output_distribution=step_params['QuantileTransformer'][
                        'output_distribution'
                    ]
                ),
            )
        except KeyError as e:
            raise PipelineCreationError(
                f"Invalid qtransf configuration: missing key {str(e)}"
            ) from e
        except Exception as e:
            raise PipelineCreationError(
                f"Failed to create qtransf step: {str(e)}"
            ) from e

    @staticmethod
    def _create_poly_feature_step(step_params) -> tuple:
        try:
            return (
                'poly_feature',
                PolynomialFeatures(
                    degree=step_params['PolynomialFeatures']['degree']
                ),
            )
        except KeyError as e:
            raise PipelineCreationError(
                f"Invalid poly_feature configuration: missing key {str(e)}"
            ) from e
        except Exception as e:
            raise PipelineCreationError(
                f"Failed to create poly_feature step: {str(e)}"
            ) from e

    @staticmethod
    def _create_stdscaler_step(step_params) -> tuple:
        try:
            return (
                'stdscaler',
                StandardScaler(
                    with_mean=step_params['StandardScaler']['with_mean'],
                    with_std=step_params['StandardScaler']['with_std'],
                ),
            )
        except KeyError as e:
            raise PipelineCreationError(
                f"Invalid stdscaler configuration: missing key {str(e)}"
            ) from e
        except Exception as e:
            raise PipelineCreationError(
                f"Failed to create stdscaler step: {str(e)}"
            ) from e

    @staticmethod
    def _create_model_step(model_path: str) -> tuple:
        if not os.path.exists(model_path):
            raise PipelineCreationError(
                f"Model artifact not found: {model_path}"
            )

        try:
            with open(model_path, 'rb') as file:
                model = pickle.load(file)
            return ('model', model)
        except pickle.UnpicklingError as e:
            raise PipelineCreationError(
                f"Failed to unpickle model from {model_path}: {str(e)}"
            ) from e
        except Exception as e:
            raise PipelineCreationError(
                f"Failed to load model from {model_path}: {str(e)}"
            ) from e

    @staticmethod
    def create_partial_pipeline(pipeline: Pipeline) -> Pipeline:
        if not pipeline.steps:
            raise PipelineCreationError("Pipeline has no steps")

        if pipeline.steps[-1][0] == 'model':
            return Pipeline(pipeline.steps[:-1])
        return pipeline
