import json
import os
import tempfile
from typing import Dict, Generator, List

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.main import app
from api_mlops_project.pipeline_utils import PipelineCreator


@pytest.fixture(scope="session")
def test_client() -> Generator[TestClient, None, None]:
    """FastAPI TestClient for API testing."""
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def sample_data_path() -> str:
    """Path to the sample data file."""
    return "data/sample.json"


@pytest.fixture(scope="session")
def dataset_path() -> str:
    """Path to the main dataset file."""
    return "data/dataset.parquet"


@pytest.fixture(scope="session")
def config_path() -> str:
    """Path to the pipeline configuration file."""
    return "artifacts/pipeline.jsonc"


@pytest.fixture(scope="session")
def sample_data_dict() -> List[Dict]:
    """Sample data as a list of dictionaries."""
    with open("data/sample.json", "r") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def sample_dataframe(sample_data_dict: List[Dict]) -> pd.DataFrame:
    """Sample data as a pandas DataFrame."""
    return pd.DataFrame(sample_data_dict)


@pytest.fixture(scope="session")
def dataset_dataframe(dataset_path: str) -> pd.DataFrame:
    """Full dataset loaded as a DataFrame."""
    return DataLoader.read_data_dataframe(dataset_path)


@pytest.fixture(scope="session")
def pipeline(config_path: str):
    """Loaded sklearn pipeline from config file."""
    return PipelineCreator.create_pipeline_from_file(config_path)


@pytest.fixture
def valid_single_data() -> Dict:
    """Valid single data point for prediction."""
    return {
        "vibration_x": 44.9700689935,
        "vibration_y": 90.0999391234,
        "vibration_z": 10.2298092532,
    }


@pytest.fixture
def valid_batch_data(sample_data_dict: List[Dict]) -> List[Dict]:
    """Valid batch data for batch prediction."""
    return [
        {k: v for k, v in item.items() if k != "time"}
        for item in sample_data_dict
    ]


@pytest.fixture
def temp_parquet_file(
    dataset_dataframe: pd.DataFrame,
) -> Generator[str, None, None]:
    """Temporary parquet file with sample data."""
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as temp:
        dataset_dataframe.head(10).to_parquet(temp.name, index=False)
        temp_filename = temp.name
    yield temp_filename
    os.unlink(temp_filename)


@pytest.fixture
def temp_csv_file(
    sample_dataframe: pd.DataFrame,
) -> Generator[str, None, None]:
    """Temporary CSV file with sample data."""
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as temp:
        sample_dataframe.to_csv(temp.name, index=False)
        temp_filename = temp.name
    yield temp_filename
    os.unlink(temp_filename)


@pytest.fixture
def temp_json_file(
    sample_dataframe: pd.DataFrame,
) -> Generator[str, None, None]:
    """Temporary JSON file with sample data."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as temp:
        sample_dataframe.to_json(temp.name, orient="records")
        temp_filename = temp.name
    yield temp_filename
    os.unlink(temp_filename)


@pytest.fixture
def temp_invalid_file() -> Generator[str, None, None]:
    """Temporary invalid file for testing error handling."""
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as temp:
        temp.write(b"invalid content")
        temp_filename = temp.name
    yield temp_filename
    os.unlink(temp_filename)


@pytest.fixture
def prediction_assertions():
    """Fixture providing assertion utilities for prediction responses."""

    class PredictionAssertions:
        @staticmethod
        def assert_valid_prediction_value(value: str) -> None:
            """Assert that a prediction value is either '-1' or '1'."""
            assert value in ["-1", "1"], f"Invalid prediction value: {value}"

        @staticmethod
        def assert_predict_response(response: Dict) -> None:
            """Assert the structure of a /predict endpoint response."""
            assert "status" in response
            assert response["status"] == "success"
            assert "predicted_class" in response
            PredictionAssertions.assert_valid_prediction_value(
                response["predicted_class"]
            )

        @staticmethod
        def assert_predict_batch_response(response: Dict) -> None:
            """Assert the structure of a /predict_batch endpoint response."""
            assert "status" in response
            assert response["status"] == "success"
            assert "predicted_class" in response
            predictions = json.loads(response["predicted_class"])
            assert isinstance(predictions, list)
            assert len(predictions) > 0
            for pred in predictions:
                assert pred in [-1, 1], f"Invalid batch prediction: {pred}"

        @staticmethod
        def assert_predictions_values(predictions: List[int]) -> None:
            """Assert that all prediction values are either -1 or 1."""
            unique_values = np.unique(predictions)
            for value in unique_values:
                assert value in [-1, 1], f"Invalid value {value} in predictions"

        @staticmethod
        def assert_process_data_response(response: Dict) -> None:
            """Assert the structure of a /process_data endpoint response."""
            assert "predictions" in response
            assert isinstance(response["predictions"], list)
            assert len(response["predictions"]) > 0
            PredictionAssertions.assert_predictions_values(response["predictions"])

        @staticmethod
        def assert_dataframe_valid(dataframe: pd.DataFrame) -> None:
            """Assert that a DataFrame passes all DataFrameChecker validations."""
            checker = DataFrameChecker(dataframe)
            validated_df = checker.pipeline_checker()
            assert isinstance(validated_df, pd.DataFrame)
            assert not validated_df.empty
            assert all(col in validated_df.columns for col in ["vibration_x", "vibration_y", "vibration_z"])

    return PredictionAssertions
