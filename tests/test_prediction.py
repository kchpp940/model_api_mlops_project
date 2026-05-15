import sys
from typing import Dict, Optional

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, '.')

from api_mlops_project.main import app

client = TestClient(app)

SAMPLE_SINGLE_INPUT = {
    'vibration_x': 50.0,
    'vibration_y': 85.0,
    'vibration_z': 10.0,
}

SAMPLE_BATCH_INPUT = [
    {'vibration_x': 50.0, 'vibration_y': 85.0, 'vibration_z': 10.0},
    {'vibration_x': 55.0, 'vibration_y': 80.0, 'vibration_z': 12.0},
    {'vibration_x': 45.0, 'vibration_y': 90.0, 'vibration_z': 8.0},
]


def check_model_output(model_output):
    unique_values = np.unique(model_output)
    for value in unique_values:
        assert value in [-1, 1], f'Invalid value {value} in model output'


def test_prediction_values():
    predictions = [-1, 1, -1, 1, 1, -1, 1]
    check_model_output(predictions)


def assert_common_response_structure(response: Dict, prediction_source: str, expected_row_count: Optional[int] = None):
    assert response['status'] == 'success'
    assert response['pipeline_version'] == 'unknown'
    assert response['prediction_source'] == prediction_source
    assert 'input_summary' in response
    assert 'row_count' in response['input_summary']
    assert 'feature_count' in response['input_summary']
    assert 'feature_names' in response['input_summary']
    assert 'column_stats' in response['input_summary']
    if expected_row_count is not None:
        assert response['input_summary']['row_count'] == expected_row_count
    feature_names = response['input_summary']['feature_names']
    for feature in feature_names:
        assert feature in response['input_summary']['column_stats']
        assert 'min' in response['input_summary']['column_stats'][feature]
        assert 'max' in response['input_summary']['column_stats'][feature]
        assert 'mean' in response['input_summary']['column_stats'][feature]


def test_predict_endpoint():
    response = client.post('/predict', json=SAMPLE_SINGLE_INPUT)
    assert response.status_code == 200
    data = response.json()
    assert_common_response_structure(data, 'single', expected_row_count=1)
    assert 'predicted_class' in data
    assert data['predicted_class'] in ['-1', '1']
    assert 'interpretation' in data
    assert data['interpretation'] in ['正常', '异常']
    assert data['input_summary']['feature_count'] == 3


def test_predict_batch_endpoint():
    response = client.post('/predict_batch', json=SAMPLE_BATCH_INPUT)
    assert response.status_code == 200
    data = response.json()
    assert_common_response_structure(data, 'batch', expected_row_count=3)
    assert 'predictions' in data
    assert isinstance(data['predictions'], list)
    assert len(data['predictions']) == 3
    for pred in data['predictions']:
        assert 'predicted_class' in pred
        assert pred['predicted_class'] in [-1, 1]
        assert 'interpretation' in pred
        assert pred['interpretation'] in ['正常', '异常']
        assert (pred['predicted_class'] == 1 and pred['interpretation'] == '正常') or \
               (pred['predicted_class'] == -1 and pred['interpretation'] == '异常')
    assert 'interpretation' in data
    assert '共 3 条记录' in data['interpretation']
    assert 'total_count' in data
    assert data['total_count'] == 3
    assert 'abnormal_count' in data
    assert 'normal_count' in data
    assert data['abnormal_count'] + data['normal_count'] == 3
    predicted_classes = [p['predicted_class'] for p in data['predictions']]
    check_model_output(predicted_classes)
    assert data['input_summary']['feature_count'] == 3


def test_predict_path_endpoint():
    response = client.post('/predict_path')
    assert response.status_code == 200
    data = response.json()
    assert_common_response_structure(data, 'path')
    assert 'predictions' in data
    assert isinstance(data['predictions'], list)
    assert len(data['predictions']) > 0
    for pred in data['predictions']:
        assert 'predicted_class' in pred
        assert pred['predicted_class'] in [-1, 1]
        assert 'interpretation' in pred
        assert pred['interpretation'] in ['正常', '异常']
    assert 'interpretation' in data
    assert '共' in data['interpretation']
    assert '条记录' in data['interpretation']
    assert 'total_count' in data
    assert data['total_count'] == len(data['predictions'])
    assert 'abnormal_count' in data
    assert 'normal_count' in data
    assert data['abnormal_count'] + data['normal_count'] == data['total_count']
    predicted_classes = [p['predicted_class'] for p in data['predictions']]
    check_model_output(predicted_classes)
    assert data['input_summary']['row_count'] == data['total_count']


def test_predict_interpretation_mapping():
    response = client.post('/predict', json=SAMPLE_SINGLE_INPUT)
    data = response.json()
    predicted_class = int(data['predicted_class'])
    if predicted_class == 1:
        assert data['interpretation'] == '正常'
    else:
        assert data['interpretation'] == '异常'
