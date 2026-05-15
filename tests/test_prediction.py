import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_mlops_project.main import app

client = TestClient(app)

DATA_PATH = 'data/dataset.parquet'


@pytest.fixture
def sample_single_input():
    return {
        'vibration_x': 44.970069,
        'vibration_y': 90.099939,
        'vibration_z': 10.229809,
    }


@pytest.fixture
def sample_batch_input():
    return [
        {
            'vibration_x': 44.970069,
            'vibration_y': 90.099939,
            'vibration_z': 10.229809,
        },
        {
            'vibration_x': 44.970069,
            'vibration_y': 90.424614,
            'vibration_z': 10.229809,
        },
        {
            'vibration_x': 52.762277,
            'vibration_y': 90.099939,
            'vibration_z': 11.853186,
        },
    ]


class TestPredictEndpoint:
    def test_predict_single_success(self, sample_single_input):
        response = client.post('/predict', json=sample_single_input)
        assert response.status_code == 200
        data = response.json()
        assert 'status' in data
        assert data['status'] == 'success'
        assert 'predicted_class' in data
        predicted = int(data['predicted_class'])
        assert predicted in [-1, 1]

    def test_predict_response_structure(self, sample_single_input):
        response = client.post('/predict', json=sample_single_input)
        data = response.json()
        assert isinstance(data, dict)
        assert set(data.keys()) == {'status', 'predicted_class'}
        assert isinstance(data['status'], str)
        assert isinstance(data['predicted_class'], str)

    @pytest.mark.xfail(reason='Known bug: returns HTTPException object instead of raising it, so status is 200 instead of 400')
    def test_predict_missing_field(self):
        invalid_input = {'vibration_x': 44.97, 'vibration_y': 90.10}
        response = client.post('/predict', json=invalid_input)
        assert response.status_code == 400

    @pytest.mark.xfail(reason='Known bug: returns HTTPException object instead of raising it, so status is 200 instead of 400')
    def test_predict_negative_value(self, sample_single_input):
        sample_single_input['vibration_x'] = -10.5
        response = client.post('/predict', json=sample_single_input)
        assert response.status_code == 400

    @pytest.mark.xfail(reason='Known bug: returns HTTPException object instead of raising it, so status is 200 instead of 400')
    def test_predict_wrong_type(self, sample_single_input):
        sample_single_input['vibration_x'] = 'not_a_number'
        response = client.post('/predict', json=sample_single_input)
        assert response.status_code == 400

    @pytest.mark.xfail(reason='Known bug: returns HTTPException object instead of raising it, so status is 200 instead of 400')
    def test_predict_empty_body(self):
        response = client.post('/predict', json={})
        assert response.status_code == 400


class TestPredictBatchEndpoint:
    def test_predict_batch_success(self, sample_batch_input):
        response = client.post('/predict_batch', json=sample_batch_input)
        assert response.status_code == 200
        data = response.json()
        assert 'status' in data
        assert data['status'] == 'success'
        assert 'predicted_class' in data
        predictions = json.loads(data['predicted_class'])
        assert isinstance(predictions, list)
        assert len(predictions) == len(sample_batch_input)
        for pred in predictions:
            assert pred in [-1, 1]

    def test_predict_batch_response_structure(self, sample_batch_input):
        response = client.post('/predict_batch', json=sample_batch_input)
        data = response.json()
        assert isinstance(data, dict)
        assert set(data.keys()) == {'status', 'predicted_class'}
        assert isinstance(data['status'], str)
        assert isinstance(data['predicted_class'], str)
        predictions = json.loads(data['predicted_class'])
        assert isinstance(predictions, list)
        for pred in predictions:
            assert isinstance(pred, int)

    def test_predict_batch_single_record(self, sample_single_input):
        response = client.post('/predict_batch', json=[sample_single_input])
        assert response.status_code == 200
        data = response.json()
        predictions = json.loads(data['predicted_class'])
        assert len(predictions) == 1
        assert predictions[0] in [-1, 1]

    def test_predict_batch_empty_list(self):
        response = client.post('/predict_batch', json=[])
        assert response.status_code == 400

    @pytest.mark.xfail(reason='Known bug: missing fields in batch records are filled with 0 by fillna_and_drop, silently accepting invalid data')
    def test_predict_batch_invalid_record(self, sample_batch_input):
        sample_batch_input[0].pop('vibration_z')
        response = client.post('/predict_batch', json=sample_batch_input)
        assert response.status_code == 400

    def test_predict_batch_negative_values(self, sample_batch_input):
        sample_batch_input[1]['vibration_y'] = -5.0
        response = client.post('/predict_batch', json=sample_batch_input)
        assert response.status_code == 400


class TestPredictPathEndpoint:
    def test_predict_path_success(self):
        response = client.post('/predict_path')
        assert response.status_code == 200
        data = response.json()
        assert 'status' in data
        assert data['status'] == 'success'
        assert 'predicted_class' in data
        predictions = json.loads(data['predicted_class'])
        assert isinstance(predictions, list)
        assert len(predictions) > 0
        for pred in predictions:
            assert pred in [-1, 1]

    def test_predict_path_response_structure(self):
        response = client.post('/predict_path')
        data = response.json()
        assert isinstance(data, dict)
        assert set(data.keys()) == {'status', 'predicted_class'}
        assert isinstance(data['status'], str)
        assert isinstance(data['predicted_class'], str)
        predictions = json.loads(data['predicted_class'])
        assert isinstance(predictions, list)
        for pred in predictions:
            assert isinstance(pred, int)

    def test_predict_path_matches_dataset_size(self):
        df = pd.read_parquet(DATA_PATH)
        expected_count = len(df)
        response = client.post('/predict_path')
        data = response.json()
        predictions = json.loads(data['predicted_class'])
        assert len(predictions) == expected_count


class TestModelConsistency:
    def test_predict_consistent_output(self, sample_single_input):
        response1 = client.post('/predict', json=sample_single_input)
        response2 = client.post('/predict', json=sample_single_input)
        assert response1.json()['predicted_class'] == response2.json()['predicted_class']

    def test_predict_batch_consistent_output(self, sample_batch_input):
        response1 = client.post('/predict_batch', json=sample_batch_input)
        response2 = client.post('/predict_batch', json=sample_batch_input)
        pred1 = json.loads(response1.json()['predicted_class'])
        pred2 = json.loads(response2.json()['predicted_class'])
        assert pred1 == pred2

    def test_predict_path_consistent_output(self):
        response1 = client.post('/predict_path')
        response2 = client.post('/predict_path')
        pred1 = json.loads(response1.json()['predicted_class'])
        pred2 = json.loads(response2.json()['predicted_class'])
        assert pred1 == pred2

    def test_single_vs_batch_consistency(self, sample_single_input):
        single_response = client.post('/predict', json=sample_single_input)
        batch_response = client.post('/predict_batch', json=[sample_single_input])
        single_pred = int(single_response.json()['predicted_class'])
        batch_preds = json.loads(batch_response.json()['predicted_class'])
        assert single_pred == batch_preds[0]

    def test_predict_path_contains_valid_values(self):
        response = client.post('/predict_path')
        data = response.json()
        predictions = json.loads(data['predicted_class'])
        unique_preds = set(predictions)
        assert unique_preds.issubset({-1, 1})
        assert len(unique_preds) >= 1


class TestIntegrationPipeline:
    def test_full_pipeline_single_prediction(self, sample_single_input):
        response = client.post('/predict', json=sample_single_input)
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        predicted = int(data['predicted_class'])
        assert predicted in [-1, 1]

    def test_full_pipeline_batch_prediction(self, sample_batch_input):
        response = client.post('/predict_batch', json=sample_batch_input)
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        predictions = json.loads(data['predicted_class'])
        assert all(p in [-1, 1] for p in predictions)

    def test_full_pipeline_path_prediction(self):
        response = client.post('/predict_path')
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        predictions = json.loads(data['predicted_class'])
        assert all(p in [-1, 1] for p in predictions)
