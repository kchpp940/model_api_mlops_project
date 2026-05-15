import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd

from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.feature_engineering_predict import FeatureEngPredict
from api_mlops_project.pipeline_utils import PipelineCreator

CONFIG_PATH = 'artifacts/pipeline.jsonc'


class JobStatus(str, Enum):
    PENDING = 'pending'
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'


class JobStore:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def create_job(self, total_count: int) -> str:
        job_id = str(uuid.uuid4())
        self._jobs[job_id] = {
            'job_id': job_id,
            'status': JobStatus.PENDING,
            'total_count': total_count,
            'success_count': 0,
            'fail_count': 0,
            'created_at': datetime.utcnow().isoformat(),
            'started_at': None,
            'completed_at': None,
            'result': None,
            'error': None,
        }
        return job_id

    def update_status(self, job_id: str, status: JobStatus):
        if job_id in self._jobs:
            self._jobs[job_id]['status'] = status
            if status == JobStatus.RUNNING:
                self._jobs[job_id]['started_at'] = datetime.utcnow().isoformat()
            elif status in (JobStatus.COMPLETED, JobStatus.FAILED):
                self._jobs[job_id]['completed_at'] = datetime.utcnow().isoformat()

    def set_error(self, job_id: str, error: str):
        if job_id in self._jobs:
            self._jobs[job_id]['status'] = JobStatus.FAILED
            self._jobs[job_id]['error'] = error
            self._jobs[job_id]['completed_at'] = datetime.utcnow().isoformat()

    def set_result(self, job_id: str, result: Dict[str, Any], success_count: int, fail_count: int):
        if job_id in self._jobs:
            self._jobs[job_id]['result'] = result
            self._jobs[job_id]['success_count'] = success_count
            self._jobs[job_id]['fail_count'] = fail_count

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)


job_store = JobStore()


def _build_prediction_detail(value: int, row: Dict[str, float]) -> Dict[str, Any]:
    max_vibration = max(row.get('vibration_x', 0), row.get('vibration_y', 0), row.get('vibration_z', 0))
    if value == -1:
        interpretation = f'Anomaly detected. Max vibration axis value: {max_vibration:.4f}.'
    else:
        interpretation = f'Normal. Max vibration axis value: {max_vibration:.4f}.'
    return {
        'predicted_class': value,
        'interpretation': interpretation,
    }


def _build_input_summary(dataframe: pd.DataFrame) -> Dict[str, Any]:
    return {
        'total_records': len(dataframe),
        'columns': list(dataframe.columns),
        'vibration_x': {
            'min': float(dataframe['vibration_x'].min()),
            'max': float(dataframe['vibration_x'].max()),
            'mean': float(dataframe['vibration_x'].mean()),
        },
        'vibration_y': {
            'min': float(dataframe['vibration_y'].min()),
            'max': float(dataframe['vibration_y'].max()),
            'mean': float(dataframe['vibration_y'].mean()),
        },
        'vibration_z': {
            'min': float(dataframe['vibration_z'].min()),
            'max': float(dataframe['vibration_z'].max()),
            'mean': float(dataframe['vibration_z'].mean()),
        },
    }


PIPELINE_VERSION = '1.0.0'
PREDICTION_SOURCE = 'batch'


async def process_batch_job(job_id: str, json_data: List[Dict]):
    try:
        job_store.update_status(job_id, JobStatus.RUNNING)

        dataframe = pd.DataFrame(json_data)
        total_count = len(dataframe)

        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            CONFIG_PATH
        )
        if pipeline_transform is None:
            raise ValueError('Pipeline creation failed!')

        _, dataframe_output = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )

        input_records = json_data
        predictions_raw = dataframe_output['svm_predict'].tolist()

        predictions = []
        abnormal_count = 0
        normal_count = 0

        for idx, value in enumerate(predictions_raw):
            detail = _build_prediction_detail(value, input_records[idx])
            predictions.append(detail)
            if detail['predicted_class'] == 'abnormal':
                abnormal_count += 1
            else:
                normal_count += 1

        success_count = len(predictions)
        fail_count = total_count - success_count

        result = {
            'status': 'success',
            'total_count': total_count,
            'abnormal_count': abnormal_count,
            'normal_count': normal_count,
            'input_summary': _build_input_summary(dataframe_input),
            'pipeline_version': PIPELINE_VERSION,
            'prediction_source': PREDICTION_SOURCE,
            'predictions': predictions,
        }

        job_store.set_result(job_id, result, success_count, fail_count)
        job_store.update_status(job_id, JobStatus.COMPLETED)

    except Exception as e:
        DataFrameChecker._log_failure(str(e))
        job_store.set_error(job_id, str(e))
