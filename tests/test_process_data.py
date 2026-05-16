import io
import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_mlops_project.main import app
from api_mlops_project.file_manager import FileManager

client = TestClient(app)
file_manager = FileManager(output_dir='output')


@pytest.fixture(autouse=True)
def cleanup_output_dir():
    yield
    for filename in os.listdir('output'):
        filepath = os.path.join('output', filename)
        if os.path.isfile(filepath):
            os.remove(filepath)


def load_sample_data():
    return {
        'csv': ('sample.csv', open('data/sample.csv', 'rb'), 'text/csv'),
        'json': ('sample.json', open('data/sample.json', 'rb'), 'application/json'),
        'parquet': ('sample.parquet', open('data/sample.parquet', 'rb'), 'application/octet-stream'),
    }


def test_process_data_json_only():
    files = load_sample_data()
    try:
        response = client.post(
            '/process_data',
            files={'file': files['csv']},
            params={'output_format': 'json_only'}
        )
        assert response.status_code == 200
        data = response.json()
        assert 'predictions' in data
        assert 'row_count' in data
        assert data['row_count'] == 3
        assert 'status' in data
        assert data['status'] == 'success'
        assert 'download_url' not in data
        assert 'file_format' not in data
    finally:
        for _, f, _ in files.values():
            f.close()


@pytest.mark.parametrize('file_format,expected_ext', [
    ('csv', '.csv'),
    ('json', '.json'),
    ('parquet', '.parquet'),
])
def test_process_data_with_file(file_format, expected_ext):
    files = load_sample_data()
    try:
        response = client.post(
            '/process_data',
            files={'file': files['csv']},
            params={'output_format': 'with_file', 'file_format': file_format}
        )
        assert response.status_code == 200
        data = response.json()
        assert 'predictions' in data
        assert 'row_count' in data
        assert data['row_count'] == 3
        assert 'download_url' in data
        assert 'file_format' in data
        assert data['file_format'] == file_format
        assert expected_ext in data['download_url']

        download_url = data['download_url']
        download_response = client.get(download_url)
        assert download_response.status_code == 200

        file_content = download_response.content
        if file_format == 'csv':
            df = pd.read_csv(io.BytesIO(file_content))
        elif file_format == 'json':
            df = pd.read_json(io.BytesIO(file_content), orient='records')
        elif file_format == 'parquet':
            df = pd.read_parquet(io.BytesIO(file_content))

        assert 'prediction' in df.columns
        assert len(df) == 3
        assert set(df['prediction'].unique()).issubset({-1, 1})

        original_cols = ['time', 'vibration_x', 'vibration_y', 'vibration_z']
        for col in original_cols:
            assert col in df.columns
    finally:
        for _, f, _ in files.values():
            f.close()


def test_download_path_traversal():
    response = client.get('/download/../tests/test_prediction.py')
    assert response.status_code == 404


def test_download_nonexistent_file():
    response = client.get('/download/nonexistent_file.csv')
    assert response.status_code == 404


@pytest.mark.parametrize('input_format', ['csv', 'json', 'parquet'])
def test_different_input_formats(input_format):
    files = load_sample_data()
    try:
        response = client.post(
            '/process_data',
            files={'file': files[input_format]},
            params={'output_format': 'with_file', 'file_format': 'csv'}
        )
        assert response.status_code == 200
        data = response.json()
        assert data['row_count'] == 3
        assert 'download_url' in data

        download_url = data['download_url']
        download_response = client.get(download_url)
        assert download_response.status_code == 200

        df = pd.read_csv(io.BytesIO(download_response.content))
        assert 'prediction' in df.columns
        assert len(df) == 3
    finally:
        for _, f, _ in files.values():
            f.close()


def test_row_order_preserved():
    files = load_sample_data()
    try:
        original_df = pd.read_csv('data/sample.csv')
        response = client.post(
            '/process_data',
            files={'file': files['csv']},
            params={'output_format': 'with_file', 'file_format': 'csv'}
        )
        assert response.status_code == 200
        data = response.json()

        download_url = data['download_url']
        download_response = client.get(download_url)
        result_df = pd.read_csv(io.BytesIO(download_response.content))

        assert len(result_df) == len(original_df)
        for col in original_df.columns:
            assert (result_df[col].values == original_df[col].values).all()
    finally:
        for _, f, _ in files.values():
            f.close()
