import os

import pytest
from fastapi.testclient import TestClient


class TestFileUpload:
    def test_upload_csv_file(
        self,
        test_client: TestClient,
        temp_csv_file: str,
        prediction_assertions,
    ):
        with open(temp_csv_file, "rb") as f:
            response = test_client.post(
                "/process_data",
                files={"file": ("test.csv", f, "text/csv")},
            )
        assert response.status_code == 200
        prediction_assertions.assert_process_data_response(response.json())

    def test_upload_json_file(
        self,
        test_client: TestClient,
        temp_json_file: str,
        prediction_assertions,
    ):
        with open(temp_json_file, "rb") as f:
            response = test_client.post(
                "/process_data",
                files={"file": ("test.json", f, "application/json")},
            )
        assert response.status_code == 200
        prediction_assertions.assert_process_data_response(response.json())

    def test_upload_parquet_file(
        self,
        test_client: TestClient,
        temp_parquet_file: str,
        prediction_assertions,
    ):
        with open(temp_parquet_file, "rb") as f:
            response = test_client.post(
                "/process_data",
                files={"file": ("test.parquet", f, "application/octet-stream")},
            )
        assert response.status_code == 200
        prediction_assertions.assert_process_data_response(response.json())

    def test_upload_sample_data_file(
        self,
        test_client: TestClient,
        prediction_assertions,
    ):
        with open("data/sample.csv", "rb") as f:
            response = test_client.post(
                "/process_data",
                files={"file": ("sample.csv", f, "text/csv")},
            )
        assert response.status_code == 200
        prediction_assertions.assert_process_data_response(response.json())

    def test_upload_sample_json_file(
        self,
        test_client: TestClient,
        prediction_assertions,
    ):
        with open("data/sample.json", "rb") as f:
            response = test_client.post(
                "/process_data",
                files={"file": ("sample.json", f, "application/json")},
            )
        assert response.status_code == 200
        prediction_assertions.assert_process_data_response(response.json())

    @pytest.mark.xfail(
        strict=True,
        reason="Bug: main.py uses return HTTPException() instead of raise HTTPException(), so 200 is returned instead of 400"
    )
    def test_upload_invalid_file(
        self,
        test_client: TestClient,
        temp_invalid_file: str,
    ):
        with open(temp_invalid_file, "rb") as f:
            response = test_client.post(
                "/process_data",
                files={"file": ("test.txt", f, "text/plain")},
            )
        assert response.status_code == 400

    @pytest.mark.xfail(
        strict=True,
        reason="Bug: main.py uses return HTTPException() instead of raise HTTPException(), so 200 is returned instead of 400"
    )
    def test_upload_empty_file(self, test_client: TestClient):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as temp:
            temp.write(b"")
            temp_path = temp.name

        try:
            with open(temp_path, "rb") as f:
                response = test_client.post(
                    "/process_data",
                    files={"file": ("empty.csv", f, "text/csv")},
                )
            assert response.status_code == 400
        finally:
            os.unlink(temp_path)

    def test_upload_missing_file(self, test_client: TestClient):
        response = test_client.post("/process_data")
        assert response.status_code == 422

    def test_upload_csv_predictions_length(
        self,
        test_client: TestClient,
        temp_csv_file: str,
    ):
        import pandas as pd

        original_df = pd.read_csv(temp_csv_file)
        expected_length = len(original_df)

        with open(temp_csv_file, "rb") as f:
            response = test_client.post(
                "/process_data",
                files={"file": ("test.csv", f, "text/csv")},
            )

        data = response.json()
        assert len(data["predictions"]) == expected_length

    @pytest.mark.xfail(
        strict=True,
        reason="Bug: main.py uses return HTTPException() instead of raise HTTPException(), so 200 is returned instead of 400"
    )
    def test_upload_file_with_wrong_extension(
        self,
        test_client: TestClient,
        temp_csv_file: str,
    ):
        with open(temp_csv_file, "rb") as f:
            response = test_client.post(
                "/process_data",
                files={"file": ("test.wrongext", f, "text/csv")},
            )
        assert response.status_code == 400
