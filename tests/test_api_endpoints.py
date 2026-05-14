import io
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_mlops_project.main import app
from api_mlops_project.shape import ErrorCode


client = TestClient(app)


def assert_error_response(
    response,
    expected_status_code: int,
    expected_code: str,
    expected_source: str,
    expected_message_keyword: str = None,
):
    """
    Helper function to verify standardized error response structure.

    Args:
        response: The HTTP response from the API.
        expected_status_code: Expected HTTP status code.
        expected_code: Expected error code from ErrorCode.
        expected_source: Expected source endpoint.
        expected_message_keyword: Optional keyword to check in error message.
    """
    assert response.status_code == expected_status_code
    data = response.json()
    assert 'error' in data
    error = data['error']
    assert 'code' in error
    assert 'message' in error
    assert 'source' in error
    assert error['code'] == expected_code
    assert error['source'] == expected_source
    if expected_message_keyword:
        assert expected_message_keyword.lower() in error['message'].lower()


class TestGetDataEndpoint:
    """Tests for the /get_data endpoint."""

    def test_get_data_success(self):
        """Test that GET /get_data returns data successfully."""
        response = client.get('/get_data')
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, dict)
        assert 'vibration_x' in data
        assert 'vibration_y' in data
        assert 'vibration_z' in data

    def test_get_data_empty_dataframe(self):
        """Test that GET /get_data returns standardized error when DataFrame is empty."""
        def mock_read_empty_dataframe(path):
            return pd.DataFrame()

        with patch(
            'api_mlops_project.main.DataLoader.read_data_dataframe',
            side_effect=mock_read_empty_dataframe,
        ):
            response = client.get('/get_data')
            assert_error_response(
                response,
                expected_status_code=400,
                expected_code=ErrorCode.EMPTY_DATA,
                expected_source='/get_data',
                expected_message_keyword='empty',
            )

    def test_get_data_none_dataframe(self):
        """Test that GET /get_data returns standardized error when DataFrame is None."""
        def mock_read_none_dataframe(path):
            return None

        with patch(
            'api_mlops_project.main.DataLoader.read_data_dataframe',
            side_effect=mock_read_none_dataframe,
        ):
            response = client.get('/get_data')
            assert_error_response(
                response,
                expected_status_code=400,
                expected_code=ErrorCode.EMPTY_DATA,
                expected_source='/get_data',
                expected_message_keyword='none',
            )

    def test_get_data_file_read_error(self):
        """Test that GET /get_data returns standardized error on file read exception."""
        def mock_read_raises_exception(path):
            raise Exception('Mocked file read error')

        with patch(
            'api_mlops_project.main.DataLoader.read_data_dataframe',
            side_effect=mock_read_raises_exception,
        ):
            response = client.get('/get_data')
            assert_error_response(
                response,
                expected_status_code=400,
                expected_code=ErrorCode.FILE_READ_ERROR,
                expected_source='/get_data',
                expected_message_keyword='Mocked file read error',
            )


class TestPredictEndpoint:
    """Tests for the /predict endpoint."""

    @pytest.fixture
    def valid_input_data(self):
        """Provide valid input data for prediction."""
        return {
            'time': 0.0411428571428571,
            'vibration_x': 44.970068993506494,
            'vibration_y': 90.09993912337664,
            'vibration_z': 10.229809253246753,
        }

    def test_predict_success(self, valid_input_data):
        """Test that POST /predict returns prediction successfully."""
        response = client.post('/predict', json=valid_input_data)
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert 'predicted_class' in data

    def test_predict_missing_column(self):
        """Test that POST /predict returns standardized error when required column is missing."""
        invalid_data = {
            'time': 0.0411428571428571,
            'vibration_x': 44.970068993506494,
            'vibration_y': 90.09993912337664,
        }
        response = client.post('/predict', json=invalid_data)
        assert_error_response(
            response,
            expected_status_code=400,
            expected_code=ErrorCode.MISSING_COLUMN,
            expected_source='/predict',
            expected_message_keyword='vibration_z',
        )

    def test_predict_negative_values(self):
        """Test that POST /predict returns standardized error when data has negative values."""
        invalid_data = {
            'time': 0.0411428571428571,
            'vibration_x': -44.970068993506494,
            'vibration_y': 90.09993912337664,
            'vibration_z': 10.229809253246753,
        }
        response = client.post('/predict', json=invalid_data)
        assert_error_response(
            response,
            expected_status_code=400,
            expected_code=ErrorCode.NEGATIVE_VALUES,
            expected_source='/predict',
            expected_message_keyword='negative',
        )

    def test_predict_pipeline_creation_failed(self, valid_input_data):
        """Test that POST /predict returns standardized error when pipeline creation fails."""
        def mock_create_pipeline_failed(path):
            return None

        with patch(
            'api_mlops_project.main.PipelineCreator.create_pipeline_from_file',
            side_effect=mock_create_pipeline_failed,
        ):
            response = client.post('/predict', json=valid_input_data)
            assert_error_response(
                response,
                expected_status_code=400,
                expected_code=ErrorCode.PIPELINE_LOAD_FAILED,
                expected_source='/predict',
                expected_message_keyword='Pipeline creation failed',
            )

    def test_predict_pipeline_exception(self, valid_input_data):
        """Test that POST /predict returns standardized error when pipeline raises exception."""
        def mock_create_pipeline_exception(path):
            raise Exception('Mocked pipeline error')

        with patch(
            'api_mlops_project.main.PipelineCreator.create_pipeline_from_file',
            side_effect=mock_create_pipeline_exception,
        ):
            response = client.post('/predict', json=valid_input_data)
            assert_error_response(
                response,
                expected_status_code=400,
                expected_code=ErrorCode.VALIDATION_ERROR,
                expected_source='/predict',
                expected_message_keyword='Mocked pipeline error',
            )


class TestProcessDataEndpoint:
    """Tests for the /process_data endpoint."""

    @pytest.fixture
    def valid_csv_content(self):
        """Provide valid CSV content for testing."""
        return 'time,vibration_x,vibration_y,vibration_z\n0.0411428571428571,44.970068993506494,90.09993912337664,10.229809253246753\n0.0822857142857142,45.123456789,91.123456789,11.123456789'

    def test_process_data_success(self, valid_csv_content):
        """Test that POST /process_data processes file successfully."""
        files = {
            'file': (
                'test_data.csv',
                io.BytesIO(valid_csv_content.encode('utf-8')),
                'text/csv',
            )
        }
        response = client.post('/process_data', files=files)
        assert response.status_code == 200
        data = response.json()
        assert 'predictions' in data
        assert isinstance(data['predictions'], list)

    def test_process_data_empty_file(self):
        """Test that POST /process_data returns standardized error when file is empty."""
        files = {
            'file': (
                'empty.csv',
                io.BytesIO(b''),
                'text/csv',
            )
        }
        response = client.post('/process_data', files=files)
        assert response.status_code == 400
        data = response.json()
        assert 'error' in data

    def test_process_data_missing_columns(self):
        """Test that POST /process_data returns standardized error when columns are missing."""
        invalid_csv = 'time,vibration_x,vibration_y\n0.0411428571428571,44.970068993506494,90.09993912337664'
        files = {
            'file': (
                'invalid.csv',
                io.BytesIO(invalid_csv.encode('utf-8')),
                'text/csv',
            )
        }
        response = client.post('/process_data', files=files)
        assert_error_response(
            response,
            expected_status_code=400,
            expected_code=ErrorCode.MISSING_COLUMN,
            expected_source='/process_data',
            expected_message_keyword='vibration_z',
        )

    def test_process_data_pipeline_creation_failed(self, valid_csv_content):
        """Test that POST /process_data returns standardized error when pipeline creation fails."""
        def mock_create_pipeline_failed(path):
            return None

        with patch(
            'api_mlops_project.main.PipelineCreator.create_pipeline_from_file',
            side_effect=mock_create_pipeline_failed,
        ):
            files = {
                'file': (
                    'test_data.csv',
                    io.BytesIO(valid_csv_content.encode('utf-8')),
                    'text/csv',
                )
            }
            response = client.post('/process_data', files=files)
            assert_error_response(
                response,
                expected_status_code=400,
                expected_code=ErrorCode.PIPELINE_LOAD_FAILED,
                expected_source='/process_data',
                expected_message_keyword='Pipeline creation failed',
            )


class TestPredictBatchEndpoint:
    """Tests for the /predict_batch endpoint."""

    @pytest.fixture
    def valid_batch_data(self):
        """Provide valid batch data for testing."""
        return [
            {
                'time': 0.0411428571428571,
                'vibration_x': 44.970068993506494,
                'vibration_y': 90.09993912337664,
                'vibration_z': 10.229809253246753,
            },
            {
                'time': 0.0822857142857142,
                'vibration_x': 45.123456789,
                'vibration_y': 91.123456789,
                'vibration_z': 11.123456789,
            },
        ]

    def test_predict_batch_success(self, valid_batch_data):
        """Test that POST /predict_batch returns batch predictions successfully."""
        response = client.post('/predict_batch', json=valid_batch_data)
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert 'predicted_class' in data

    def test_predict_batch_missing_column(self):
        """Test that POST /predict_batch returns standardized error when column is missing."""
        invalid_data = [
            {
                'time': 0.0411428571428571,
                'vibration_x': 44.970068993506494,
                'vibration_y': 90.09993912337664,
            }
        ]
        response = client.post('/predict_batch', json=invalid_data)
        assert_error_response(
            response,
            expected_status_code=400,
            expected_code=ErrorCode.MISSING_COLUMN,
            expected_source='/predict_batch',
            expected_message_keyword='vibration_z',
        )

    def test_predict_batch_pipeline_creation_failed(self, valid_batch_data):
        """Test that POST /predict_batch returns standardized error when pipeline creation fails."""
        def mock_create_pipeline_failed(path):
            return None

        with patch(
            'api_mlops_project.main.PipelineCreator.create_pipeline_from_file',
            side_effect=mock_create_pipeline_failed,
        ):
            response = client.post('/predict_batch', json=valid_batch_data)
            assert_error_response(
                response,
                expected_status_code=400,
                expected_code=ErrorCode.PIPELINE_LOAD_FAILED,
                expected_source='/predict_batch',
                expected_message_keyword='Pipeline creation failed',
            )


class TestPredictPathEndpoint:
    """Tests for the /predict_path endpoint."""

    def test_predict_path_success(self):
        """Test that POST /predict_path returns predictions successfully."""
        response = client.post('/predict_path')
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'success'
        assert 'predicted_class' in data

    def test_predict_path_empty_dataframe(self):
        """Test that POST /predict_path returns standardized error when DataFrame is empty."""
        def mock_read_empty_dataframe(path):
            return pd.DataFrame()

        with patch(
            'api_mlops_project.main.DataLoader.read_data_dataframe',
            side_effect=mock_read_empty_dataframe,
        ):
            response = client.post('/predict_path')
            assert_error_response(
                response,
                expected_status_code=400,
                expected_code=ErrorCode.EMPTY_DATA,
                expected_source='/predict_path',
                expected_message_keyword='empty',
            )

    def test_predict_path_pipeline_creation_failed(self):
        """Test that POST /predict_path returns standardized error when pipeline creation fails."""
        def mock_create_pipeline_failed(path):
            return None

        with patch(
            'api_mlops_project.main.PipelineCreator.create_pipeline_from_file',
            side_effect=mock_create_pipeline_failed,
        ):
            response = client.post('/predict_path')
            assert_error_response(
                response,
                expected_status_code=400,
                expected_code=ErrorCode.PIPELINE_LOAD_FAILED,
                expected_source='/predict_path',
                expected_message_keyword='Pipeline creation failed',
            )


class TestErrorResponseStructure:
    """Tests to verify error response structure is consistent across all endpoints."""

    def test_error_response_has_standard_structure(self):
        """Test that all error responses have the standardized structure."""
        with patch(
            'api_mlops_project.main.DataLoader.read_data_dataframe',
            side_effect=lambda x: None,
        ):
            response = client.get('/get_data')
            data = response.json()
            assert isinstance(data, dict)
            assert 'error' in data
            assert isinstance(data['error'], dict)
            error = data['error']
            assert 'code' in error
            assert isinstance(error['code'], str)
            assert 'message' in error
            assert isinstance(error['message'], str)
            assert 'source' in error
            assert isinstance(error['source'], str)

    def test_error_response_status_code_400(self):
        """Test that expected errors return 400 status code."""
        with patch(
            'api_mlops_project.main.DataLoader.read_data_dataframe',
            side_effect=lambda x: None,
        ):
            response = client.get('/get_data')
            assert response.status_code == 400

    def test_error_response_json_content_type(self):
        """Test that error responses have JSON content type."""
        with patch(
            'api_mlops_project.main.DataLoader.read_data_dataframe',
            side_effect=lambda x: None,
        ):
            response = client.get('/get_data')
            assert 'application/json' in response.headers.get(
                'content-type', ''
            )

    def test_error_code_from_constants(self):
        """Test that error codes match the ErrorCode constants."""
        with patch(
            'api_mlops_project.main.DataLoader.read_data_dataframe',
            side_effect=lambda x: None,
        ):
            response = client.get('/get_data')
            data = response.json()
            error_code = data['error']['code']
            assert error_code in [
                ErrorCode.EMPTY_DATA,
                ErrorCode.MISSING_COLUMN,
                ErrorCode.NEGATIVE_VALUES,
                ErrorCode.INVALID_DATATYPE,
                ErrorCode.PIPELINE_LOAD_FAILED,
                ErrorCode.FILE_READ_ERROR,
                ErrorCode.VALIDATION_ERROR,
                ErrorCode.UNKNOWN_ERROR,
            ]


class TestEndpointNaming:
    """Tests to verify endpoint naming matches requirements."""

    def test_get_data_endpoint_exists(self):
        """Test that /get_data endpoint exists."""
        response = client.get('/get_data')
        assert response.status_code != 404

    def test_old_data_endpoint_removed(self):
        """Test that old /data endpoint no longer exists."""
        response = client.get('/data')
        assert response.status_code == 404

    def test_process_data_endpoint_exists(self):
        """Test that /process_data endpoint exists."""
        response = client.post('/process_data')
        assert response.status_code != 404

    def test_predict_endpoint_exists(self):
        """Test that /predict endpoint exists."""
        response = client.post('/predict', json={})
        assert response.status_code != 404
