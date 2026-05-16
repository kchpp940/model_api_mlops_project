import json
from typing import Dict, List

import pytest
from fastapi.testclient import TestClient


class TestGetDataEndpoint:
    def test_get_data_success(self, test_client: TestClient):
        response = test_client.get("/data")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, dict)
        assert len(data) > 0

    def test_get_data_contains_vibration_columns(self, test_client: TestClient):
        response = test_client.get("/data")
        data = response.json()
        assert "vibration_x" in data
        assert "vibration_y" in data
        assert "vibration_z" in data

    def test_get_data_column_values_are_dicts(self, test_client: TestClient):
        response = test_client.get("/data")
        data = response.json()
        for column in ["vibration_x", "vibration_y", "vibration_z"]:
            assert isinstance(data[column], dict)
            assert len(data[column]) > 0


class TestPredictEndpoint:
    def test_predict_success(
        self,
        test_client: TestClient,
        valid_single_data: Dict,
        prediction_assertions,
    ):
        response = test_client.post("/predict", json=valid_single_data)
        assert response.status_code == 200
        prediction_assertions.assert_predict_response(response.json())

    @pytest.mark.xfail(
        strict=True,
        reason="Bug: main.py uses return HTTPException() instead of raise HTTPException(), so 200 is returned instead of 400"
    )
    def test_predict_invalid_data_missing_column(self, test_client: TestClient):
        invalid_data = {
            "vibration_x": 1.0,
            "vibration_y": 2.0,
        }
        response = test_client.post("/predict", json=invalid_data)
        assert response.status_code == 400

    @pytest.mark.xfail(
        strict=True,
        reason="Bug: main.py uses return HTTPException() instead of raise HTTPException(), so 200 is returned instead of 400"
    )
    def test_predict_invalid_data_negative_values(
        self, test_client: TestClient
    ):
        invalid_data = {
            "vibration_x": -1.0,
            "vibration_y": 2.0,
            "vibration_z": 3.0,
        }
        response = test_client.post("/predict", json=invalid_data)
        assert response.status_code == 400

    @pytest.mark.xfail(
        strict=True,
        reason="Bug: main.py uses return HTTPException() instead of raise HTTPException(), so 200 is returned instead of 400"
    )
    def test_predict_empty_body(self, test_client: TestClient):
        response = test_client.post("/predict", json={})
        assert response.status_code == 400

    def test_predict_consistent_results(
        self,
        test_client: TestClient,
        valid_single_data: Dict,
        prediction_assertions,
    ):
        response1 = test_client.post("/predict", json=valid_single_data)
        response2 = test_client.post("/predict", json=valid_single_data)
        assert response1.json()["predicted_class"] == response2.json()["predicted_class"]


class TestPredictBatchEndpoint:
    def test_predict_batch_success(
        self,
        test_client: TestClient,
        valid_batch_data: List[Dict],
        prediction_assertions,
    ):
        response = test_client.post("/predict_batch", json=valid_batch_data)
        assert response.status_code == 200
        prediction_assertions.assert_predict_batch_response(response.json())

    def test_predict_batch_single_record(
        self,
        test_client: TestClient,
        valid_single_data: Dict,
        prediction_assertions,
    ):
        response = test_client.post("/predict_batch", json=[valid_single_data])
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        predictions = json.loads(data["predicted_class"])
        assert len(predictions) == 1

    def test_predict_batch_empty_list(self, test_client: TestClient):
        response = test_client.post("/predict_batch", json=[])
        assert response.status_code == 400

    def test_predict_batch_invalid_data(
        self, test_client: TestClient
    ):
        invalid_data = [{"wrong_column": 1.0}]
        response = test_client.post("/predict_batch", json=invalid_data)
        assert response.status_code == 400

    def test_predict_batch_mixed_invalid_data(
        self, test_client: TestClient
    ):
        mixed_data = [
            {"vibration_x": 1.0, "vibration_y": 2.0, "vibration_z": 3.0},
            {"wrong_column": 1.0},
        ]
        response = test_client.post("/predict_batch", json=mixed_data)
        assert response.status_code == 400


class TestPredictPathEndpoint:
    def test_predict_path_success(
        self,
        test_client: TestClient,
        prediction_assertions,
    ):
        response = test_client.post("/predict_path")
        assert response.status_code == 200
        prediction_assertions.assert_predict_batch_response(response.json())

    def test_predict_path_response_structure(
        self, test_client: TestClient
    ):
        response = test_client.post("/predict_path")
        data = response.json()
        assert "status" in data
        assert "predicted_class" in data


class TestApiEdgeCases:
    def test_predict_with_extra_columns(
        self,
        test_client: TestClient,
        valid_single_data: Dict,
        prediction_assertions,
    ):
        data_with_extra = {**valid_single_data, "extra_column": 42.0}
        response = test_client.post("/predict", json=data_with_extra)
        assert response.status_code == 200

    def test_predict_with_integer_values(
        self,
        test_client: TestClient,
    ):
        integer_data = {
            "vibration_x": 44,
            "vibration_y": 90,
            "vibration_z": 10,
        }
        response = test_client.post("/predict", json=integer_data)
        assert response.status_code == 200

    def test_predict_batch_large_payload(
        self,
        test_client: TestClient,
        valid_single_data: Dict,
        prediction_assertions,
    ):
        large_batch = [valid_single_data] * 100
        response = test_client.post("/predict_batch", json=large_batch)
        assert response.status_code == 200
        data = response.json()
        predictions = json.loads(data["predicted_class"])
        assert len(predictions) == 100
