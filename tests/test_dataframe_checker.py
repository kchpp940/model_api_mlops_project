import numpy as np
import pandas as pd
import pytest

from api_mlops_project.dataframe_checker import DataFrameChecker


class TestDataFrameChecker:
    def test_check_empty_dataframe_valid(self, dataset_dataframe: pd.DataFrame):
        checker = DataFrameChecker(dataset_dataframe)
        result = checker.check_empty_dataframe()
        assert result is checker

    def test_check_empty_dataframe_invalid(self):
        empty_df = pd.DataFrame()
        checker = DataFrameChecker(empty_df)
        with pytest.raises(ValueError, match="The DataFrame is empty!"):
            checker.check_empty_dataframe()

    def test_fill_na_and_drop_with_time_column(self):
        data = {
            "time": [1.0, 2.0, 3.0],
            "vibration_x": [1.0, None, 3.0],
            "vibration_y": [4.0, 5.0, None],
            "vibration_z": [7.0, 8.0, 9.0],
        }
        df = pd.DataFrame(data)
        checker = DataFrameChecker(df)
        result = checker.fill_na_and_drop()
        assert result is checker
        processed_df = checker.get_dataframe()
        assert "time" not in processed_df.columns
        assert processed_df.isnull().sum().sum() == 0

    def test_fill_na_and_drop_without_time_column(self):
        data = {
            "vibration_x": [1.0, None, 3.0],
            "vibration_y": [4.0, 5.0, None],
            "vibration_z": [7.0, 8.0, 9.0],
        }
        df = pd.DataFrame(data)
        checker = DataFrameChecker(df)
        result = checker.fill_na_and_drop()
        assert result is checker
        processed_df = checker.get_dataframe()
        assert processed_df.isnull().sum().sum() == 0

    def test_check_expected_columns_valid(self, dataset_dataframe: pd.DataFrame):
        checker = DataFrameChecker(dataset_dataframe)
        result = checker.check_expected_columns()
        assert result is checker

    def test_check_expected_columns_invalid(self):
        data = {
            "wrong_col": [1.0, 2.0, 3.0],
            "vibration_y": [4.0, 5.0, 6.0],
            "vibration_z": [7.0, 8.0, 9.0],
        }
        df = pd.DataFrame(data)
        checker = DataFrameChecker(df)
        with pytest.raises(ValueError, match="Expected column 'vibration_x' not found!"):
            checker.check_expected_columns()

    def test_check_positive_values_valid(self, dataset_dataframe: pd.DataFrame):
        checker = DataFrameChecker(dataset_dataframe)
        result = checker.check_positive_values()
        assert result is checker

    def test_check_positive_values_invalid(self):
        data = {
            "vibration_x": [1.0, -2.0, 3.0],
            "vibration_y": [4.0, 5.0, 6.0],
            "vibration_z": [7.0, 8.0, 9.0],
        }
        df = pd.DataFrame(data)
        checker = DataFrameChecker(df)
        with pytest.raises(ValueError, match="The DataFrame contains negative values!"):
            checker.check_positive_values()

    def test_check_datatype_float_valid(self, dataset_dataframe: pd.DataFrame):
        checker = DataFrameChecker(dataset_dataframe)
        result = checker.check_datatype_float()
        assert result is checker

    def test_check_datatype_float_invalid(self):
        data = {
            "vibration_x": [1, 2, 3],
            "vibration_y": [4.0, 5.0, 6.0],
            "vibration_z": [7.0, 8.0, 9.0],
        }
        df = pd.DataFrame(data)
        df["vibration_x"] = df["vibration_x"].astype(int)
        checker = DataFrameChecker(df)
        with pytest.raises(ValueError, match="Column vibration_x does not have float datatype!"):
            checker.check_datatype_float()

    def test_pipeline_checker_valid(self, dataset_dataframe: pd.DataFrame):
        checker = DataFrameChecker(dataset_dataframe)
        result = checker.pipeline_checker()
        assert isinstance(result, pd.DataFrame)
        assert not result.empty

    def test_pipeline_checker_invalid_missing_column(self):
        data = {
            "vibration_x": [1.0, 2.0, 3.0],
            "vibration_y": [4.0, 5.0, 6.0],
        }
        df = pd.DataFrame(data)
        checker = DataFrameChecker(df)
        with pytest.raises(ValueError):
            checker.pipeline_checker()

    def test_get_dataframe(self, sample_dataframe: pd.DataFrame):
        checker = DataFrameChecker(sample_dataframe)
        result = checker.get_dataframe()
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(sample_dataframe)

    def test_log_failure(self, capsys):
        import os
        import datetime

        test_exception = Exception("Test error message")
        DataFrameChecker._log_failure(test_exception)

        log_path = "logs/failure.log"
        assert os.path.exists(log_path)

        with open(log_path, "r") as f:
            log_content = f.read()

        assert "Test error message" in log_content
        assert "Failure" in log_content
