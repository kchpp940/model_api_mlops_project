import json
import os
import pickle
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.feature_engineering_predict import FeatureEngPredict
from api_mlops_project.pipeline_utils import PipelineCreator


class HealthErrorCode:
    DATA_FILE_MISSING = 'DATA_FILE_MISSING'
    DATA_FILE_READ_ERROR = 'DATA_FILE_READ_ERROR'
    PIPELINE_CONFIG_MISSING = 'PIPELINE_CONFIG_MISSING'
    PIPELINE_CONFIG_INVALID = 'PIPELINE_CONFIG_INVALID'
    PIPELINE_CONFIG_PARSE_ERROR = 'PIPELINE_CONFIG_PARSE_ERROR'
    MODEL_ARTIFACT_MISSING = 'MODEL_ARTIFACT_MISSING'
    MODEL_ARTIFACT_LOAD_FAILED = 'MODEL_ARTIFACT_LOAD_FAILED'
    PIPELINE_CREATION_FAILED = 'PIPELINE_CREATION_FAILED'
    FEATURE_COLUMNS_MISMATCH = 'FEATURE_COLUMNS_MISMATCH'
    FEATURE_COLUMNS_CHECK_FAILED = 'FEATURE_COLUMNS_CHECK_FAILED'
    PREDICTION_PIPELINE_FAILED = 'PREDICTION_PIPELINE_FAILED'
    UNKNOWN_ERROR = 'UNKNOWN_ERROR'


@dataclass
class HealthCheckContext:
    config_path: str = 'artifacts/pipeline.jsonc'
    data_path: str = 'data/dataset.parquet'
    expected_features: List[str] = field(
        default_factory=lambda: ['vibration_x', 'vibration_y', 'vibration_z']
    )
    test_sample: Dict[str, float] = field(
        default_factory=lambda: {
            'vibration_x': 0.1,
            'vibration_y': 0.2,
            'vibration_z': 0.3,
        }
    )


@dataclass
class CheckResult:
    name: str
    status: str
    details: Optional[str] = None
    error_code: Optional[str] = None
    passed: bool = True

    def to_dict(self) -> Dict[str, Optional[str]]:
        result = {'status': self.status}
        if self.details is not None:
            result['details'] = self.details
        if self.error_code is not None:
            result['error_code'] = self.error_code
        return result


def _ok(name: str, details: str) -> CheckResult:
    return CheckResult(name=name, status='ok', details=details, passed=True)


def _error(
    name: str,
    error_code: str,
    details: str,
) -> CheckResult:
    return CheckResult(
        name=name,
        status='error',
        details=details,
        error_code=error_code,
        passed=False,
    )


def check_data_file(ctx: HealthCheckContext) -> CheckResult:
    try:
        if os.path.exists(ctx.data_path):
            return _ok('data_file', f'Found at {ctx.data_path}')
        return _error(
            'data_file',
            HealthErrorCode.DATA_FILE_MISSING,
            f'Missing data file at {ctx.data_path}',
        )
    except Exception as e:
        return _error(
            'data_file',
            HealthErrorCode.DATA_FILE_READ_ERROR,
            str(e),
        )


def check_pipeline_config(ctx: HealthCheckContext) -> CheckResult:
    try:
        if not os.path.exists(ctx.config_path):
            return _error(
                'pipeline_config',
                HealthErrorCode.PIPELINE_CONFIG_MISSING,
                f'Missing config file at {ctx.config_path}',
            )
        with open(ctx.config_path, 'rb') as f:
            config = json.load(f)
        if 'steps' in config and 'model' in config['steps']:
            model_path = config['steps']['model']
            return _ok(
                'pipeline_config',
                f'Valid config, model path: {model_path}',
            )
        return _error(
            'pipeline_config',
            HealthErrorCode.PIPELINE_CONFIG_INVALID,
            'Invalid config structure: missing steps or model',
        )
    except json.JSONDecodeError as e:
        return _error(
            'pipeline_config',
            HealthErrorCode.PIPELINE_CONFIG_PARSE_ERROR,
            f'Config parse error: {str(e)}',
        )
    except Exception as e:
        return _error(
            'pipeline_config',
            HealthErrorCode.PIPELINE_CONFIG_INVALID,
            str(e),
        )


def check_model_artifact(ctx: HealthCheckContext) -> CheckResult:
    try:
        if not os.path.exists(ctx.config_path):
            return _error(
                'model_artifact',
                HealthErrorCode.MODEL_ARTIFACT_LOAD_FAILED,
                'Cannot check model: config file missing',
            )
        with open(ctx.config_path, 'rb') as f:
            config = json.load(f)
        if 'steps' not in config or 'model' not in config['steps']:
            return _error(
                'model_artifact',
                HealthErrorCode.MODEL_ARTIFACT_LOAD_FAILED,
                'Model path not found in config',
            )
        model_path = config['steps']['model']
        if not os.path.exists(model_path):
            return _error(
                'model_artifact',
                HealthErrorCode.MODEL_ARTIFACT_MISSING,
                f'Missing model file at {model_path}',
            )
        with open(model_path, 'rb') as f:
            pickle.load(f)
        return _ok(
            'model_artifact',
            f'Successfully loaded model from {model_path}',
        )
    except pickle.UnpicklingError as e:
        return _error(
            'model_artifact',
            HealthErrorCode.MODEL_ARTIFACT_LOAD_FAILED,
            f'Model unpickle error: {str(e)}',
        )
    except Exception as e:
        return _error(
            'model_artifact',
            HealthErrorCode.MODEL_ARTIFACT_LOAD_FAILED,
            str(e),
        )


def check_pipeline_creation(ctx: HealthCheckContext) -> CheckResult:
    try:
        pipeline = PipelineCreator.create_pipeline_from_file(ctx.config_path)
        if pipeline is not None:
            return _ok('pipeline_creation', 'Pipeline created successfully')
        return _error(
            'pipeline_creation',
            HealthErrorCode.PIPELINE_CREATION_FAILED,
            'Pipeline creation returned None',
        )
    except Exception as e:
        return _error(
            'pipeline_creation',
            HealthErrorCode.PIPELINE_CREATION_FAILED,
            str(e),
        )


def check_feature_columns(ctx: HealthCheckContext) -> CheckResult:
    try:
        if not os.path.exists(ctx.data_path):
            return _error(
                'feature_columns',
                HealthErrorCode.FEATURE_COLUMNS_CHECK_FAILED,
                'Cannot check features: data file missing',
            )
        df = DataLoader.read_data_dataframe(ctx.data_path)
        if df is None or df.empty:
            return _error(
                'feature_columns',
                HealthErrorCode.FEATURE_COLUMNS_CHECK_FAILED,
                'Cannot check features: data file is empty or None',
            )
        actual_columns = list(df.columns)
        if 'time' in actual_columns:
            actual_columns.remove('time')
        missing_cols = [c for c in ctx.expected_features if c not in actual_columns]
        extra_cols = [c for c in actual_columns if c not in ctx.expected_features and c != 'time']
        if not missing_cols:
            details = f'Expected columns found: {ctx.expected_features}'
            if extra_cols:
                details += f' (extra columns: {extra_cols})'
            return _ok('feature_columns', details)
        return _error(
            'feature_columns',
            HealthErrorCode.FEATURE_COLUMNS_MISMATCH,
            f'Missing expected columns: {missing_cols}',
        )
    except Exception as e:
        return _error(
            'feature_columns',
            HealthErrorCode.FEATURE_COLUMNS_CHECK_FAILED,
            str(e),
        )


def check_prediction_pipeline(ctx: HealthCheckContext) -> CheckResult:
    try:
        test_df = pd.DataFrame(ctx.test_sample, index=[0])
        checker = DataFrameChecker(test_df)
        checked_df = checker.pipeline_checker()
        pipeline = PipelineCreator.create_pipeline_from_file(ctx.config_path)
        if pipeline is None:
            raise ValueError('Pipeline is None')
        prediction, _ = FeatureEngPredict.process_dataframe(checked_df, pipeline)
        if prediction is not None and len(prediction) > 0:
            return _ok(
                'prediction_pipeline',
                f'Prediction successful, result: {prediction[0]}',
            )
        return _error(
            'prediction_pipeline',
            HealthErrorCode.PREDICTION_PIPELINE_FAILED,
            'Prediction returned empty result',
        )
    except Exception as e:
        return _error(
            'prediction_pipeline',
            HealthErrorCode.PREDICTION_PIPELINE_FAILED,
            str(e),
        )


CHECK_FUNCTIONS: List[Callable[[HealthCheckContext], CheckResult]] = [
    check_data_file,
    check_pipeline_config,
    check_model_artifact,
    check_pipeline_creation,
    check_feature_columns,
    check_prediction_pipeline,
]


def run_health_checks(
    ctx: Optional[HealthCheckContext] = None,
) -> Dict:
    if ctx is None:
        ctx = HealthCheckContext()

    report = {
        'service_alive': True,
        'model_ready': True,
        'checks': {},
        'errors': [],
        'checked_paths': {
            'config_path': ctx.config_path,
            'data_path': ctx.data_path,
        },
    }

    for check_fn in CHECK_FUNCTIONS:
        try:
            result = check_fn(ctx)
        except Exception as e:
            result = CheckResult(
                name=check_fn.__name__.replace('check_', ''),
                status='error',
                details=f'Unhandled exception: {str(e)}',
                error_code=HealthErrorCode.UNKNOWN_ERROR,
                passed=False,
            )
        report['checks'][result.name] = result.to_dict()
        if not result.passed:
            report['model_ready'] = False
            if result.error_code and result.details:
                report['errors'].append(f'{result.error_code}: {result.details}')
            elif result.error_code:
                report['errors'].append(result.error_code)
            elif result.details:
                report['errors'].append(f'{result.name}: {result.details}')
            else:
                report['errors'].append(result.name)

    report['status'] = 'healthy' if report['model_ready'] else 'degraded'
    return report
