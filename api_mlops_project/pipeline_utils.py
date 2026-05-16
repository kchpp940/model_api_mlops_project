import json
import os
import pickle
import re
from typing import Any, Dict, Optional, Tuple

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    QuantileTransformer,
    StandardScaler,
)


class PipelineConfigError(Exception):
    """Raised when there is an error in the pipeline configuration."""
    pass


class ArtifactNotFoundError(Exception):
    """Raised when an artifact file cannot be found."""
    pass


class ModelLoadError(Exception):
    """Raised when a model fails to load."""
    pass


class StepCreationError(Exception):
    """Raised when a pipeline step cannot be created."""
    pass


def strip_jsonc_comments(content: str) -> str:
    """
    Remove C-style comments (// and /* */) from JSONC content.

    Handles both line comments (// ...) and block comments (/* ... */).
    Preserves comments that appear inside string literals.

    Args:
        content: Raw JSONC content as a string.

    Returns:
        Clean JSON content with comments removed, safe for json.loads().
    """
    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|\'(?:\\.|[^\\\'])*\'|"(?:\\.|[^\\"])*"',
        re.DOTALL | re.MULTILINE,
    )

    def _strip_match(match: re.Match) -> str:
        matched = match.group(0)
        if matched.startswith('/'):
            return ''
        return matched

    return pattern.sub(_strip_match, content)


class ConfigParser:
    """Parses JSONC configuration files for pipeline definitions."""

    @staticmethod
    def parse_config(config_path: str) -> Dict[str, Any]:
        """
        Read and parse a JSONC configuration file.

        Strips C-style comments before parsing, allowing true JSONC support.

        Args:
            config_path: Path to the JSONC configuration file.

        Returns:
            Parsed configuration dictionary.

        Raises:
            PipelineConfigError: If the file cannot be read or parsed.
            ArtifactNotFoundError: If the file does not exist.
        """
        if not os.path.exists(config_path):
            raise ArtifactNotFoundError(
                f'Configuration file not found: {config_path}'
            )

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                raw_content = f.read()
            clean_content = strip_jsonc_comments(raw_content)
            return json.loads(clean_content)
        except json.JSONDecodeError as e:
            raise PipelineConfigError(
                f'Failed to parse config file {config_path}: {e}'
            ) from e
        except IOError as e:
            raise PipelineConfigError(
                f'Failed to read config file {config_path}: {e}'
            ) from e


class ArtifactResolver:
    """
    Resolves artifact paths, supporting multiple environments.

    Handles local paths, Docker paths, and environment-based overrides.
    Supports a default artifact directory for simplified model registration.
    """

    DEFAULT_ARTIFACT_DIR = 'artifacts'
    DOCKER_ARTIFACT_DIR = '/home/project/artifacts'

    def __init__(self, base_dir: Optional[str] = None):
        """
        Initialize the artifact resolver.

        Args:
            base_dir: Optional base directory for artifact resolution.
                      If not provided, auto-detects based on environment.
        """
        self.base_dir = base_dir or self._detect_base_dir()

    @classmethod
    def _detect_base_dir(cls) -> str:
        """Detect the appropriate base directory based on environment."""
        if os.path.exists(cls.DOCKER_ARTIFACT_DIR):
            return os.path.dirname(cls.DOCKER_ARTIFACT_DIR)
        return os.getcwd()

    def resolve_artifact_path(self, artifact_path: str) -> str:
        """
        Resolve an artifact path to an absolute path.

        Supports:
        - Absolute paths (returned as-is)
        - Relative paths (resolved against base_dir)
        - Bare filenames (resolved against default artifact directory)

        Args:
            artifact_path: Path to resolve.

        Returns:
            Absolute path to the artifact.

        Raises:
            ArtifactNotFoundError: If the resolved path does not exist.
        """
        if os.path.isabs(artifact_path):
            resolved = artifact_path
        elif '/' in artifact_path or '\\' in artifact_path:
            resolved = os.path.join(self.base_dir, artifact_path)
        else:
            resolved = os.path.join(
                self.base_dir, self.DEFAULT_ARTIFACT_DIR, artifact_path
            )

        resolved = os.path.abspath(resolved)

        if not os.path.exists(resolved):
            raise ArtifactNotFoundError(
                f'Artifact not found at: {artifact_path} (resolved to: {resolved})'
            )

        return resolved


class ModelLoader:
    """
    Loads model artifacts from files.

    Single responsibility: load a model from a given path.
    Caching and named registration are handled externally.
    """

    def __init__(self, artifact_resolver: Optional[ArtifactResolver] = None):
        """
        Initialize the model loader.

        Args:
            artifact_resolver: Optional ArtifactResolver instance.
        """
        self.artifact_resolver = artifact_resolver or ArtifactResolver()

    def load_model(self, model_path: str) -> Any:
        """
        Load a model from a pickle file.

        Always loads from disk — no caching.

        Args:
            model_path: Path to the model pickle file.

        Returns:
            Loaded model object.

        Raises:
            ModelLoadError: If the model fails to load.
            ArtifactNotFoundError: If the model file doesn't exist.
        """
        resolved_path = self.artifact_resolver.resolve_artifact_path(model_path)

        try:
            with open(resolved_path, 'rb') as f:
                return pickle.load(f)
        except (pickle.UnpicklingError, IOError) as e:
            raise ModelLoadError(
                f'Failed to load model from {resolved_path}: {e}'
            ) from e


class StepFactory:
    """
    Factory for creating individual pipeline steps from configuration.

    Extensible: new step types can be added without modifying existing code.
    """

    _step_creators: Dict[str, callable] = {}

    @classmethod
    def register_step_creator(cls, step_name: str, creator: callable) -> None:
        """Register a custom step creator function."""
        cls._step_creators[step_name] = creator

    @staticmethod
    def _create_polynomial_features(params: Dict[str, Any]) -> PolynomialFeatures:
        """Create PolynomialFeatures step."""
        poly_params = params.get('PolynomialFeatures', {})
        return PolynomialFeatures(degree=poly_params.get('degree', 2))

    @staticmethod
    def _create_quantile_transformer(params: Dict[str, Any]) -> QuantileTransformer:
        """Create QuantileTransformer step."""
        qt_params = params.get('QuantileTransformer', {})
        return QuantileTransformer(
            output_distribution=qt_params.get('output_distribution', 'normal')
        )

    @staticmethod
    def _create_standard_scaler(params: Dict[str, Any]) -> StandardScaler:
        """Create StandardScaler step."""
        scaler_params = params.get('StandardScaler', {})
        return StandardScaler(
            with_mean=scaler_params.get('with_mean', True),
            with_std=scaler_params.get('with_std', True),
        )

    @classmethod
    def create_step(
        cls, step_name: str, step_params: Any, model_loader: ModelLoader
    ) -> Tuple[str, Any]:
        """
        Create a pipeline step from configuration.

        Args:
            step_name: Name of the step (used as step identifier in pipeline).
            step_params: Parameters for the step, or path for model step.
            model_loader: ModelLoader instance for loading models.

        Returns:
            Tuple of (step_name, step_object) for use in sklearn Pipeline.

        Raises:
            StepCreationError: If the step type is unknown or creation fails.
        """
        try:
            if step_name == 'model':
                model = model_loader.load_model(step_params)
                return ('model', model)

            if step_name in cls._step_creators:
                return (step_name, cls._step_creators[step_name](step_params))

            if step_name in ('expand_features', 'poly_feature'):
                return (step_name, cls._create_polynomial_features(step_params))

            if step_name == 'qtransf':
                return (step_name, cls._create_quantile_transformer(step_params))

            if step_name == 'stdscaler':
                return (step_name, cls._create_standard_scaler(step_params))

            raise StepCreationError(f'Unknown step type: {step_name}')

        except StepCreationError:
            raise
        except Exception as e:
            raise StepCreationError(
                f'Failed to create step "{step_name}": {e}'
            ) from e


class PipelineBuilder:
    """
    Builds scikit-learn pipelines from configuration.

    Orchestrates ConfigParser, ArtifactResolver, ModelLoader, and StepFactory
    to create complete pipelines with consistent loading rules across all
    environments (local, Docker, multi-model).
    """

    def __init__(
        self,
        config_parser: Optional[ConfigParser] = None,
        artifact_resolver: Optional[ArtifactResolver] = None,
        model_loader: Optional[ModelLoader] = None,
        step_factory: Optional[StepFactory] = None,
    ):
        """
        Initialize the pipeline builder.

        Args:
            config_parser: Optional ConfigParser instance.
            artifact_resolver: Optional ArtifactResolver instance.
            model_loader: Optional ModelLoader instance.
            step_factory: Optional StepFactory instance.
        """
        self.config_parser = config_parser or ConfigParser()
        self.artifact_resolver = artifact_resolver or ArtifactResolver()
        self.model_loader = model_loader or ModelLoader(self.artifact_resolver)
        self.step_factory = step_factory or StepFactory()

    def build_pipeline_from_config(
        self, config: Dict[str, Any]
    ) -> Pipeline:
        """
        Build a pipeline from a parsed configuration dictionary.

        Args:
            config: Parsed pipeline configuration dictionary.

        Returns:
            Constructed scikit-learn Pipeline.

        Raises:
            PipelineConfigError: If the configuration is invalid.
            StepCreationError: If a step cannot be created.
        """
        if 'steps' not in config:
            raise PipelineConfigError(
                'Configuration missing required "steps" key'
            )

        steps_config = config['steps']
        if not isinstance(steps_config, dict):
            raise PipelineConfigError(
                '"steps" must be a dictionary mapping step names to parameters'
            )

        pipeline_steps = []
        for step_name, step_params in steps_config.items():
            step = self.step_factory.create_step(
                step_name, step_params, self.model_loader
            )
            pipeline_steps.append(step)

        return Pipeline(pipeline_steps)

    def build_pipeline_from_file(self, config_path: str) -> Pipeline:
        """
        Build a pipeline from a configuration file.

        This is the primary entry point for pipeline creation.

        Args:
            config_path: Path to the JSONC configuration file.

        Returns:
            Constructed scikit-learn Pipeline.

        Raises:
            ArtifactNotFoundError: If the config file doesn't exist.
            PipelineConfigError: If the configuration is invalid.
            StepCreationError: If a step cannot be created.
            ModelLoadError: If the model fails to load.
        """
        config = self.config_parser.parse_config(config_path)
        return self.build_pipeline_from_config(config)

    def build_partial_pipeline(self, pipeline: Pipeline) -> Pipeline:
        """
        Create a partial pipeline by removing the final model step.

        Args:
            pipeline: The original pipeline.

        Returns:
            Pipeline with the final model step removed.
        """
        if pipeline.steps and pipeline.steps[-1][0] == 'model':
            return Pipeline(pipeline.steps[:-1])
        return pipeline


class PipelineCreator:
    """
    Backward-compatible facade for the new pipeline building infrastructure.

    This class maintains the original API while delegating to the new
    components under the hood.
    """

    _default_builder: Optional[PipelineBuilder] = None

    @classmethod
    def _get_builder(cls) -> PipelineBuilder:
        """Lazy-load the default pipeline builder."""
        if cls._default_builder is None:
            cls._default_builder = PipelineBuilder()
        return cls._default_builder

    @staticmethod
    def create_pipeline_from_file(jsonc_file_path: str) -> Pipeline:
        """
        Create a scikit-learn pipeline from a configuration file.

        Args:
            jsonc_file_path: Path to the JSONC configuration file.

        Returns:
            Constructed scikit-learn Pipeline.

        Raises:
            ValueError: If there is any error creating the pipeline.
        """
        try:
            return PipelineCreator._get_builder().build_pipeline_from_file(
                jsonc_file_path
            )
        except (
            ArtifactNotFoundError,
            PipelineConfigError,
            StepCreationError,
            ModelLoadError,
        ) as e:
            raise ValueError(str(e)) from e

    @staticmethod
    def create_partial_pipeline(pipeline: Pipeline) -> Pipeline:
        """
        Create a partial pipeline by removing the final model step.

        Args:
            pipeline: The original pipeline.

        Returns:
            Pipeline with the final model step removed.
        """
        return PipelineCreator._get_builder().build_partial_pipeline(pipeline)
