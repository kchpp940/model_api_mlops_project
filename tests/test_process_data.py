import io
import os
import tempfile

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_mlops_project.main import app

client = TestClient(app)

TEST_DATA = {
    'time': [0.1, 0.2, 0.3],
    'vibration_x': [1.5, 2.5, 3.5],
    'vibration_y': [4.5, 5.5, 6.5],
    'vibration_z': [7.5, 8.5, 9.5],
}


def create_test_csv():
    df = pd.DataFrame(TEST_DATA)
    return df.to_csv(index=False).encode('utf-8')


def create_test_json():
    df = pd.DataFrame(TEST_DATA)
    return df.to_json().encode('utf-8')


def create_test_parquet():
    df = pd.DataFrame(TEST_DATA)
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, engine='pyarrow')
    buf.seek(0)
    return buf.read()


def test_process_data_csv():
    response = client.post(
        '/process_data',
        files={'file': ('test.csv', create_test_csv(), 'text/csv')},
    )
    assert response.status_code == 200
    assert 'predictions' in response.json()
    assert isinstance(response.json()['predictions'], list)


def test_process_data_json():
    response = client.post(
        '/process_data',
        files={'file': ('test.json', create_test_json(), 'application/json')},
    )
    assert response.status_code == 200
    assert 'predictions' in response.json()
    assert isinstance(response.json()['predictions'], list)


def test_process_data_parquet():
    response = client.post(
        '/process_data',
        files={
            'file': (
                'test.parquet',
                create_test_parquet(),
                'application/octet-stream',
            )
        },
    )
    assert response.status_code == 200
    assert 'predictions' in response.json()
    assert isinstance(response.json()['predictions'], list)


def test_process_data_invalid_format():
    invalid_content = b'This is not a valid data file'
    response = client.post(
        '/process_data',
        files={'file': ('test.txt', invalid_content, 'text/plain')},
    )
    assert response.status_code == 400


def test_process_data_invalid_extension():
    response = client.post(
        '/process_data',
        files={'file': ('test.xyz', create_test_csv(), 'text/csv')},
    )
    assert response.status_code == 400


def test_process_data_empty_file():
    response = client.post(
        '/process_data',
        files={'file': ('empty.csv', b'', 'text/csv')},
    )
    assert response.status_code == 400


def test_process_data_temp_file_cleanup_on_success():
    temp_dir = tempfile.gettempdir()
    before_files = set(os.listdir(temp_dir))

    response = client.post(
        '/process_data',
        files={'file': ('test.csv', create_test_csv(), 'text/csv')},
    )
    assert response.status_code == 200

    after_files = set(os.listdir(temp_dir))
    new_files = after_files - before_files
    csv_temp_files = [f for f in new_files if f.endswith('.csv')]
    assert len(csv_temp_files) == 0, 'Temporary CSV file was not cleaned up'


def test_process_data_temp_file_cleanup_on_failure():
    temp_dir = tempfile.gettempdir()
    before_files = set(os.listdir(temp_dir))

    response = client.post(
        '/process_data',
        files={'file': ('test.txt', b'invalid data', 'text/plain')},
    )
    assert response.status_code == 400

    after_files = set(os.listdir(temp_dir))
    new_files = after_files - before_files
    txt_temp_files = [f for f in new_files if f.endswith('.txt')]
    assert len(txt_temp_files) == 0, 'Temporary TXT file was not cleaned up'


def test_log_file_created_on_error():
    log_path = 'logs/failure.log'
    if os.path.exists(log_path):
        os.remove(log_path)

    response = client.post(
        '/process_data',
        files={'file': ('test.txt', b'invalid data', 'text/plain')},
    )
    assert response.status_code == 400
    assert os.path.exists(log_path), 'Log file was not created'
    assert os.path.getsize(log_path) > 0, 'Log file is empty'


def test_log_directory_created():
    log_dir = 'logs'
    if os.path.exists(log_dir):
        import shutil

        shutil.rmtree(log_dir)

    response = client.post(
        '/process_data',
        files={'file': ('test.txt', b'invalid data', 'text/plain')},
    )
    assert response.status_code == 400
    assert os.path.exists(log_dir), 'Log directory was not created'
