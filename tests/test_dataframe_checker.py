import numpy as np
import pandas as pd
import pytest

from api_mlops_project.dataframe_checker import (
    DataFrameChecker,
    _is_time_column,
    normalize_column_names,
    preprocess_input_data,
)


class TestIsTimeColumn:
    """Test suite for the _is_time_column helper function."""

    @pytest.mark.parametrize('col_name', [
        'time',
        'Time',
        'TIME',
        'timestamp',
        'Timestamp',
        'TIMESTAMP',
        'date',
        'Date',
        'DATE',
        'datetime',
        'DateTime',
        'DATETIME',
        'date_time',
        'Date_Time',
        'dt',
        'event_time',
        'Event_Time',
        'create_time',
        'Create_Time',
        'created_at',
        'Created_At',
        'updated_at',
        'Updated_At',
        'record_time',
        'Record_Time',
        'log_time',
        'Log_Time',
        'data_time',
        'Data_Time',
        '  time  ',
        '  TIMESTAMP  ',
    ])
    def test_time_column_names_recognized(self, col_name):
        """Test that various time-related column names are recognized."""
        assert _is_time_column(col_name) is True

    @pytest.mark.parametrize('col_name', [
        'vibration_x',
        'vibration_y',
        'vibration_z',
        'value',
        'measurement',
        'sensor',
        'temperature',
        'pressure',
        'timeline',
        'timeout',
        'timer',
        'timeseries',
        'time_value',
        'datetime_x',
    ])
    def test_non_time_column_names_not_recognized(self, col_name):
        """Test that non-time column names are not recognized as time columns."""
        assert _is_time_column(col_name) is False


class TestNormalizeColumnNames:
    """Test suite for the normalize_column_names function."""

    def test_lowercase_conversion(self):
        """Test that column names are converted to lowercase."""
        df = pd.DataFrame({
            'Vibration_X': [1, 2, 3],
            'Vibration_Y': [4, 5, 6],
            'Vibration_Z': [7, 8, 9]
        })
        result = normalize_column_names(df)
        assert list(result.columns) == ['vibration_x', 'vibration_y', 'vibration_z']

    def test_whitespace_stripping(self):
        """Test that whitespace is stripped from column names."""
        df = pd.DataFrame({
            '  vibration_x  ': [1, 2, 3],
            ' vibration_y ': [4, 5, 6],
            '\tvibration_z\n': [7, 8, 9]
        })
        result = normalize_column_names(df)
        assert list(result.columns) == ['vibration_x', 'vibration_y', 'vibration_z']

    def test_time_column_normalized(self):
        """Test that time-related columns are normalized to 'time'."""
        df = pd.DataFrame({
            'Timestamp': [1, 2, 3],
            'vibration_x': [4, 5, 6],
            'vibration_y': [7, 8, 9],
            'vibration_z': [10, 11, 12]
        })
        result = normalize_column_names(df)
        assert 'time' in result.columns
        assert 'Timestamp' not in result.columns
        assert 'timestamp' not in result.columns

    @pytest.mark.parametrize('time_col', [
        'Time', 'TIMESTAMP', 'Date', 'DateTime',
        'Created_At', 'Updated_At', 'Event_Time'
    ])
    def test_various_time_columns_normalized(self, time_col):
        """Test that various time column variants are normalized."""
        df = pd.DataFrame({
            time_col: [1, 2, 3],
            'vibration_x': [4, 5, 6],
            'vibration_y': [7, 8, 9],
            'vibration_z': [10, 11, 12]
        })
        result = normalize_column_names(df)
        assert 'time' in result.columns
        assert time_col not in result.columns

    def test_mixed_columns(self):
        """Test normalization with mixed column types."""
        df = pd.DataFrame({
            '  TIMESTAMP  ': [1, 2, 3],
            'Vibration_X': [4, 5, 6],
            '  vibration_y ': [7, 8, 9],
            'VIBRATION_Z': [10, 11, 12]
        })
        result = normalize_column_names(df)
        assert list(result.columns) == ['time', 'vibration_x', 'vibration_y', 'vibration_z']

    def test_already_normalized_columns_unchanged(self):
        """Test that already normalized columns remain unchanged."""
        df = pd.DataFrame({
            'time': [1, 2, 3],
            'vibration_x': [4, 5, 6],
            'vibration_y': [7, 8, 9],
            'vibration_z': [10, 11, 12]
        })
        result = normalize_column_names(df)
        assert list(result.columns) == ['time', 'vibration_x', 'vibration_y', 'vibration_z']

    def test_data_preserved_after_normalization(self):
        """Test that data values are preserved after column name normalization."""
        df = pd.DataFrame({
            'Time': ['a', 'b', 'c'],
            'Vibration_X': [1, 2, 3],
            'Vibration_Y': [4.0, 5.0, 6.0],
            'Vibration_Z': ['7', '8', '9']
        })
        result = normalize_column_names(df)
        assert list(result['time']) == ['a', 'b', 'c']
        assert list(result['vibration_x']) == [1, 2, 3]


class TestDataFrameChecker:
    """Test suite for DataFrameChecker class with various input scenarios."""

    def test_integer_values_convert_to_float(self):
        """Test that integer values in feature columns are converted to float64."""
        df = pd.DataFrame({
            'vibration_x': [1, 2, 3],
            'vibration_y': [4, 5, 6],
            'vibration_z': [7, 8, 9]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert result['vibration_x'].dtype == np.float64
        assert result['vibration_y'].dtype == np.float64
        assert result['vibration_z'].dtype == np.float64
        assert list(result['vibration_x']) == [1.0, 2.0, 3.0]

    def test_numeric_string_values_convert_to_float(self):
        """Test that numeric string values in feature columns are converted to float64."""
        df = pd.DataFrame({
            'vibration_x': ['1.5', '2.5', '3.5'],
            'vibration_y': ['4.0', '5.0', '6.0'],
            'vibration_z': ['7.1', '8.2', '9.3']
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert result['vibration_x'].dtype == np.float64
        assert list(result['vibration_x']) == [1.5, 2.5, 3.5]
        assert list(result['vibration_z']) == [7.1, 8.2, 9.3]

    def test_mixed_int_and_float(self):
        """Test that mixed int and float values in feature columns work correctly."""
        df = pd.DataFrame({
            'vibration_x': [1, 2.5, 3],
            'vibration_y': [4.0, 5, 6.5],
            'vibration_z': [7, 8.0, 9]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert result['vibration_x'].dtype == np.float64
        assert list(result['vibration_x']) == [1.0, 2.5, 3.0]

    def test_time_column_dropped_no_validation(self):
        """Test that 'time' column is dropped without any validation."""
        df = pd.DataFrame({
            'time': ['not_a_number', '2024-01-02', 'any_string'],
            'vibration_x': [1.0, 2.0, 3.0],
            'vibration_y': [4.0, 5.0, 6.0],
            'vibration_z': [7.0, 8.0, 9.0]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert 'time' not in result.columns
        assert list(result.columns) == ['vibration_x', 'vibration_y', 'vibration_z']

    @pytest.mark.parametrize('time_col', [
        'Time', 'Timestamp', 'timestamp', 'Date', 'DateTime',
        'created_at', 'Created_At', 'updated_at', 'event_time'
    ])
    def test_various_time_columns_dropped(self, time_col):
        """Test that various time column variants are recognized and dropped."""
        df = pd.DataFrame({
            time_col: ['not_numeric', 'at_all', 'who_cares'],
            'vibration_x': [1, 2, 3],
            'vibration_y': [4, 5, 6],
            'vibration_z': [7, 8, 9]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert time_col not in result.columns
        assert list(result.columns) == ['vibration_x', 'vibration_y', 'vibration_z']
        assert result['vibration_x'].dtype == np.float64

    def test_multiple_time_columns_dropped(self):
        """Test that multiple time-related columns are all dropped."""
        df = pd.DataFrame({
            'time': [1, 2, 3],
            'timestamp': [4, 5, 6],
            'created_at': [7, 8, 9],
            'vibration_x': [10, 11, 12],
            'vibration_y': [13, 14, 15],
            'vibration_z': [16, 17, 18]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert 'time' not in result.columns
        assert 'timestamp' not in result.columns
        assert 'created_at' not in result.columns
        assert list(result.columns) == ['vibration_x', 'vibration_y', 'vibration_z']

    def test_na_values_filled_with_zero_in_features_only(self):
        """Test that NA/NaN values are filled with 0 only in feature columns."""
        df = pd.DataFrame({
            'vibration_x': [1.0, None, 3.0],
            'vibration_y': [np.nan, 5.0, 6.0],
            'vibration_z': [7.0, 8.0, None]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert list(result['vibration_x']) == [1.0, 0.0, 3.0]
        assert list(result['vibration_y']) == [0.0, 5.0, 6.0]
        assert list(result['vibration_z']) == [7.0, 8.0, 0.0]

    def test_json_api_single_row_input(self):
        """Test typical JSON API input with single row (like /predict endpoint)."""
        df = pd.DataFrame({
            'vibration_x': [1],
            'vibration_y': [2],
            'vibration_z': [3]
        }, index=[0])
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert len(result) == 1
        assert result['vibration_x'].iloc[0] == 1.0
        assert result['vibration_y'].dtype == np.float64

    def test_json_api_batch_input(self):
        """Test typical JSON API input with multiple rows (like /predict_batch endpoint)."""
        df = pd.DataFrame({
            'vibration_x': [1, 2, 3, 4],
            'vibration_y': [5, 6, 7, 8],
            'vibration_z': [9, 10, 11, 12]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert len(result) == 4
        assert all(result['vibration_x'].dtype == np.float64 for _ in range(1))

    def test_integer_with_time_column(self):
        """Test integer values combined with time column."""
        df = pd.DataFrame({
            'time': [1000, 1001, 1002],
            'vibration_x': [100, 200, 300],
            'vibration_y': [400, 500, 600],
            'vibration_z': [700, 800, 900]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert 'time' not in result.columns
        assert result['vibration_x'].dtype == np.float64
        assert list(result['vibration_x']) == [100.0, 200.0, 300.0]

    def test_string_integers_convert(self):
        """Test that string integers in feature columns are correctly converted."""
        df = pd.DataFrame({
            'vibration_x': ['100', '200', '300'],
            'vibration_y': ['400', '500', '600'],
            'vibration_z': ['700', '800', '900']
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert result['vibration_x'].dtype == np.float64
        assert list(result['vibration_x']) == [100.0, 200.0, 300.0]

    def test_empty_dataframe_raises_error(self):
        """Test that empty DataFrame raises ValueError."""
        df = pd.DataFrame()
        checker = DataFrameChecker(df)

        with pytest.raises(ValueError, match='The DataFrame is empty!'):
            checker.pipeline_checker()

    def test_missing_column_raises_error(self):
        """Test that missing expected feature column raises ValueError."""
        df = pd.DataFrame({
            'vibration_x': [1.0, 2.0, 3.0],
            'vibration_y': [4.0, 5.0, 6.0]
        })
        checker = DataFrameChecker(df)

        with pytest.raises(ValueError, match="Expected column 'vibration_z' not found!"):
            checker.pipeline_checker()

    def test_negative_values_raises_error(self):
        """Test that negative values in feature columns raise ValueError after conversion."""
        df = pd.DataFrame({
            'vibration_x': [1.0, -2.0, 3.0],
            'vibration_y': [4.0, 5.0, 6.0],
            'vibration_z': [7.0, 8.0, 9.0]
        })
        checker = DataFrameChecker(df)

        with pytest.raises(ValueError, match='The DataFrame contains negative values!'):
            checker.pipeline_checker()

    def test_non_numeric_string_in_feature_raises_error(self):
        """Test that non-numeric strings in feature columns raise ValueError during conversion."""
        df = pd.DataFrame({
            'vibration_x': ['abc', '2.0', '3.0'],
            'vibration_y': ['4.0', '5.0', '6.0'],
            'vibration_z': ['7.0', '8.0', '9.0']
        })
        checker = DataFrameChecker(df)

        with pytest.raises(ValueError, match='Feature column vibration_x cannot be converted to float'):
            checker.pipeline_checker()

    def test_already_float_passthrough(self):
        """Test that already float64 feature columns pass through unchanged."""
        df = pd.DataFrame({
            'vibration_x': [1.0, 2.0, 3.0],
            'vibration_y': [4.0, 5.0, 6.0],
            'vibration_z': [7.0, 8.0, 9.0]
        }, dtype=np.float64)
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert result['vibration_x'].dtype == np.float64
        assert list(result['vibration_x']) == [1.0, 2.0, 3.0]

    def test_mixed_types_in_feature_column(self):
        """Test feature columns with mixed types (int, float, string numbers)."""
        df = pd.DataFrame({
            'vibration_x': [1, 2.5, '3.0'],
            'vibration_y': ['4.5', 5, 6.0],
            'vibration_z': [7.0, '8', 9]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert result['vibration_x'].dtype == np.float64
        assert list(result['vibration_x']) == [1.0, 2.5, 3.0]
        assert list(result['vibration_y']) == [4.5, 5.0, 6.0]
        assert list(result['vibration_z']) == [7.0, 8.0, 9.0]

    def test_zero_values_allowed(self):
        """Test that zero values are allowed (not negative)."""
        df = pd.DataFrame({
            'vibration_x': [0.0, 1.0, 2.0],
            'vibration_y': [3.0, 0.0, 5.0],
            'vibration_z': [6.0, 7.0, 0.0]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert list(result['vibration_x']) == [0.0, 1.0, 2.0]

    def test_large_integer_values(self):
        """Test that large integer values convert correctly."""
        df = pd.DataFrame({
            'vibration_x': [2147483647, 1234567890, 9876543210],
            'vibration_y': [1000000, 2000000, 3000000],
            'vibration_z': [0, 1, 2]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert result['vibration_x'].dtype == np.float64
        assert result['vibration_x'].iloc[0] == 2147483647.0

    def test_custom_feature_columns(self):
        """Test that custom feature columns can be specified."""
        df = pd.DataFrame({
            'temp_a': [1, 2, 3],
            'temp_b': [4, 5, 6],
            'pressure': [7, 8, 9]
        })
        custom_features = ['temp_a', 'temp_b', 'pressure']
        checker = DataFrameChecker(df, feature_columns=custom_features)
        result = checker.pipeline_checker()

        assert result['temp_a'].dtype == np.float64
        assert list(result.columns) == custom_features

    def test_extra_columns_raise_error(self):
        """Test that unexpected columns (not features or time) raise error."""
        df = pd.DataFrame({
            'vibration_x': [1.0, 2.0, 3.0],
            'vibration_y': [4.0, 5.0, 6.0],
            'vibration_z': [7.0, 8.0, 9.0],
            'extra_col': [10, 11, 12]
        })
        checker = DataFrameChecker(df)

        with pytest.raises(ValueError, match='Unexpected columns found'):
            checker.pipeline_checker()

    def test_extra_columns_with_time_raise_error(self):
        """Test that extra columns even with time present raise error."""
        df = pd.DataFrame({
            'time': [1, 2, 3],
            'vibration_x': [1.0, 2.0, 3.0],
            'vibration_y': [4.0, 5.0, 6.0],
            'vibration_z': [7.0, 8.0, 9.0],
            'unknown_col': ['a', 'b', 'c']
        })
        checker = DataFrameChecker(df)

        with pytest.raises(ValueError, match='Unexpected columns found'):
            checker.pipeline_checker()

    def test_time_and_features_only_allowed(self):
        """Test that only time and feature columns are allowed."""
        df = pd.DataFrame({
            'time': [1, 2, 3],
            'vibration_x': [1, 2, 3],
            'vibration_y': [4, 5, 6],
            'vibration_z': [7, 8, 9]
        })
        checker = DataFrameChecker(df)
        result = checker.pipeline_checker()

        assert 'time' not in result.columns
        assert list(result.columns) == ['vibration_x', 'vibration_y', 'vibration_z']
        assert result['vibration_x'].dtype == np.float64


class TestPreprocessInputData:
    """Test suite for the unified preprocess_input_data entry point."""

    def test_preprocess_with_integer_values(self):
        """Test preprocess_input_data with integer feature values."""
        df = pd.DataFrame({
            'vibration_x': [1, 2, 3],
            'vibration_y': [4, 5, 6],
            'vibration_z': [7, 8, 9]
        })
        result = preprocess_input_data(df)

        assert result['vibration_x'].dtype == np.float64
        assert list(result['vibration_x']) == [1.0, 2.0, 3.0]

    def test_preprocess_with_string_numbers(self):
        """Test preprocess_input_data with string numeric values."""
        df = pd.DataFrame({
            'vibration_x': ['1.1', '2.2', '3.3'],
            'vibration_y': ['4.4', '5.5', '6.6'],
            'vibration_z': ['7.7', '8.8', '9.9']
        })
        result = preprocess_input_data(df)

        assert result['vibration_x'].dtype == np.float64
        assert list(result['vibration_x']) == [1.1, 2.2, 3.3]

    def test_preprocess_with_time_column(self):
        """Test preprocess_input_data drops time column without validation."""
        df = pd.DataFrame({
            'time': ['not_numeric', 'at_all', 'who_cares'],
            'vibration_x': [1, 2, 3],
            'vibration_y': [4, 5, 6],
            'vibration_z': [7, 8, 9]
        })
        result = preprocess_input_data(df)

        assert 'time' not in result.columns
        assert result['vibration_x'].dtype == np.float64

    def test_preprocess_with_timestamp_column(self):
        """Test preprocess_input_data recognizes and drops timestamp column."""
        df = pd.DataFrame({
            'Timestamp': ['2024-01-01', '2024-01-02', '2024-01-03'],
            'vibration_x': [1, 2, 3],
            'vibration_y': [4, 5, 6],
            'vibration_z': [7, 8, 9]
        })
        result = preprocess_input_data(df)

        assert 'Timestamp' not in result.columns
        assert 'timestamp' not in result.columns
        assert list(result.columns) == ['vibration_x', 'vibration_y', 'vibration_z']

    def test_preprocess_with_mixed_case_columns(self):
        """Test preprocess_input_data normalizes mixed-case column names."""
        df = pd.DataFrame({
            'Time': [1, 2, 3],
            'Vibration_X': [1, 2, 3],
            'Vibration_Y': [4, 5, 6],
            'Vibration_Z': [7, 8, 9]
        })
        result = preprocess_input_data(df)

        assert list(result.columns) == ['vibration_x', 'vibration_y', 'vibration_z']
        assert result['vibration_x'].dtype == np.float64

    def test_preprocess_with_whitespace_columns(self):
        """Test preprocess_input_data strips whitespace from column names."""
        df = pd.DataFrame({
            '  time  ': [1, 2, 3],
            ' vibration_x ': [1, 2, 3],
            '\tvibration_y\n': [4, 5, 6],
            '  VIBRATION_Z  ': [7, 8, 9]
        })
        result = preprocess_input_data(df)

        assert list(result.columns) == ['vibration_x', 'vibration_y', 'vibration_z']
        assert result['vibration_x'].dtype == np.float64

    def test_preprocess_with_multiple_time_columns(self):
        """Test preprocess_input_data drops multiple time columns."""
        df = pd.DataFrame({
            'time': [1, 2, 3],
            'Timestamp': [4, 5, 6],
            'created_at': [7, 8, 9],
            'vibration_x': [10, 11, 12],
            'vibration_y': [13, 14, 15],
            'vibration_z': [16, 17, 18]
        })
        result = preprocess_input_data(df)

        assert 'time' not in result.columns
        assert 'Timestamp' not in result.columns
        assert 'created_at' not in result.columns
        assert list(result.columns) == ['vibration_x', 'vibration_y', 'vibration_z']

    def test_preprocess_with_na_values(self):
        """Test preprocess_input_data fills NA values in feature columns."""
        df = pd.DataFrame({
            'vibration_x': [1.0, None, 3.0],
            'vibration_y': [np.nan, 5.0, 6.0],
            'vibration_z': [7.0, 8.0, None]
        })
        result = preprocess_input_data(df)

        assert list(result['vibration_x']) == [1.0, 0.0, 3.0]

    def test_preprocess_single_row(self):
        """Test preprocess_input_data with single row (API /predict style)."""
        df = pd.DataFrame({
            'vibration_x': [42],
            'vibration_y': [100],
            'vibration_z': [200]
        }, index=[0])
        result = preprocess_input_data(df)

        assert len(result) == 1
        assert result['vibration_x'].iloc[0] == 42.0
        assert result['vibration_x'].dtype == np.float64

    def test_preprocess_batch_rows(self):
        """Test preprocess_input_data with multiple rows (API /predict_batch style)."""
        df = pd.DataFrame({
            'vibration_x': [1, 2, 3, 4, 5],
            'vibration_y': [6, 7, 8, 9, 10],
            'vibration_z': [11, 12, 13, 14, 15]
        })
        result = preprocess_input_data(df)

        assert len(result) == 5
        assert result['vibration_x'].dtype == np.float64

    def test_preprocess_with_custom_features(self):
        """Test preprocess_input_data with custom feature columns."""
        df = pd.DataFrame({
            'feat_a': [1, 2, 3],
            'feat_b': [4, 5, 6]
        })
        result = preprocess_input_data(df, feature_columns=['feat_a', 'feat_b'])

        assert result['feat_a'].dtype == np.float64
        assert list(result.columns) == ['feat_a', 'feat_b']

    def test_preprocess_invalid_raises_error(self):
        """Test preprocess_input_data raises error for invalid feature data."""
        df = pd.DataFrame({
            'vibration_x': ['invalid', '2.0', '3.0'],
            'vibration_y': ['4.0', '5.0', '6.0'],
            'vibration_z': ['7.0', '8.0', '9.0']
        })

        with pytest.raises(ValueError, match='Feature column vibration_x cannot be converted to float'):
            preprocess_input_data(df)

    def test_preprocess_negative_raises_error(self):
        """Test preprocess_input_data raises error for negative values."""
        df = pd.DataFrame({
            'vibration_x': [1, -2, 3],
            'vibration_y': [4, 5, 6],
            'vibration_z': [7, 8, 9]
        })

        with pytest.raises(ValueError, match='The DataFrame contains negative values!'):
            preprocess_input_data(df)

    def test_preprocess_extra_columns_raises_error(self):
        """Test preprocess_input_data raises error for extra columns."""
        df = pd.DataFrame({
            'vibration_x': [1, 2, 3],
            'vibration_y': [4, 5, 6],
            'vibration_z': [7, 8, 9],
            'garbage': ['x', 'y', 'z']
        })

        with pytest.raises(ValueError, match='Unexpected columns found'):
            preprocess_input_data(df)

    def test_preprocess_empty_dataframe_raises_error(self):
        """Test preprocess_input_data raises error for empty DataFrame."""
        df = pd.DataFrame()

        with pytest.raises(ValueError, match='The DataFrame is empty!'):
            preprocess_input_data(df)

    def test_preprocess_preserves_data_integrity(self):
        """Test that preprocessing doesn't change the data values."""
        df = pd.DataFrame({
            'Time': ['2024-01-01', '2024-01-02', '2024-01-03'],
            'Vibration_X': [100, 200, 300],
            'Vibration_Y': [1.5, 2.5, 3.5],
            'Vibration_Z': ['42', '55', '67']
        })
        result = preprocess_input_data(df)

        assert list(result['vibration_x']) == [100.0, 200.0, 300.0]
        assert list(result['vibration_y']) == [1.5, 2.5, 3.5]
        assert list(result['vibration_z']) == [42.0, 55.0, 67.0]
