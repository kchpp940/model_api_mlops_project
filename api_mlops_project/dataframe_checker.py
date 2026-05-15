import datetime
import re
from typing import List, Optional

import numpy as np
import pandas as pd


TIME_COLUMN_PATTERNS = [
    r'^time$',
    r'^timestamp$',
    r'^date$',
    r'^datetime$',
    r'^date_time$',
    r'^dt$',
    r'^event_time$',
    r'^create_time$',
    r'^created_at$',
    r'^updated_at$',
    r'^record_time$',
    r'^log_time$',
    r'^data_time$',
]


def _is_time_column(column_name: str) -> bool:
    """
    Check if a column name represents a time-related column.

    Args:
        column_name (str): The column name to check (should be normalized to lowercase).

    Returns:
        bool: True if the column name matches any time-related pattern.
    """
    normalized = column_name.strip().lower()
    for pattern in TIME_COLUMN_PATTERNS:
        if re.match(pattern, normalized):
            return True
    return False


def normalize_column_names(
    dataframe: pd.DataFrame,
    feature_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Normalize DataFrame column names:
    1. Strip whitespace from column names
    2. Convert to lowercase
    3. If a column name matches a time-related pattern, keep as 'time' (if not already 'time')

    This ensures consistent column names before validation.

    Args:
        dataframe (pd.DataFrame): Input DataFrame with raw column names.
        feature_columns (List[str], optional): Expected feature column names.
            These should already be in their normalized form.

    Returns:
        pd.DataFrame: DataFrame with normalized column names.
    """
    new_columns = {}
    for col in dataframe.columns:
        normalized = col.strip().lower()
        if _is_time_column(normalized) and normalized != 'time':
            new_columns[col] = 'time'
        else:
            new_columns[col] = normalized
    return dataframe.rename(columns=new_columns)


class DataFrameChecker:
    """
    Class for ensuring the validity and consistency of a pandas DataFrame, primarily tailored for
    vibration data. It offers various methods to check and transform the DataFrame to meet specific criteria.

    Attributes:
        dataframe (pd.DataFrame): Input DataFrame to be checked and transformed.
        feature_columns (List[str]): List of feature column names that should be present and validated.
            Only these columns will be converted to float and checked for positive values.

    Methods:
        check_empty_dataframe: Asserts if the DataFrame is non-empty.
        drop_time_columns: Drops all time-related columns if they exist (no validation on these columns).
        check_expected_columns: Ensures all feature columns are present.
        check_no_extra_columns: Ensures no unexpected columns exist (except time-related which are dropped).
        convert_feature_columns_to_float: Converts only feature columns to float64.
        fill_na_values: Fills null values in feature columns with zeros.
        check_positive_values: Validates that feature columns have non-negative values.
        get_dataframe: Returns the processed DataFrame.
        pipeline_checker: A convenience method that applies a sequence of checks and transformations.
        _log_failure: Logs exceptions to a specified file.
    """

    DEFAULT_FEATURE_COLUMNS = ['vibration_x', 'vibration_y', 'vibration_z']

    def __init__(
        self,
        dataframe: pd.DataFrame,
        feature_columns: Optional[List[str]] = None,
    ) -> None:
        """
        Initializes the DataFrameChecker with a pandas DataFrame.

        Args:
            dataframe (pd.DataFrame): The input pandas DataFrame to be checked and transformed.
            feature_columns (List[str], optional): List of feature column names.
                Defaults to DEFAULT_FEATURE_COLUMNS.
        """
        self.dataframe = dataframe
        self.feature_columns = feature_columns or self.DEFAULT_FEATURE_COLUMNS

    def check_empty_dataframe(self) -> 'DataFrameChecker':
        """
        Check if the DataFrame is empty.

        Raises:
            ValueError: If the DataFrame is empty.

        Returns:
            DataFrameChecker: Returns self to allow method chaining.
        """
        if self.dataframe.empty:
            raise ValueError('The DataFrame is empty!')
        return self

    def drop_time_columns(self) -> 'DataFrameChecker':
        """
        Drop all time-related columns if they exist. No validation is performed on these columns.

        Time-related columns include: time, Time, timestamp, Timestamp, date, datetime,
        created_at, etc.

        Returns:
            DataFrameChecker: Returns self to allow method chaining.
        """
        time_columns = [
            col for col in self.dataframe.columns
            if _is_time_column(col)
        ]
        if time_columns:
            self.dataframe.drop(columns=time_columns, inplace=True)
        return self

    def check_expected_columns(self) -> 'DataFrameChecker':
        """
        Verify the DataFrame contains all expected feature columns.

        Raises:
            ValueError: If any expected feature column is missing.

        Returns:
            DataFrameChecker: Returns self to allow method chaining.
        """
        existing_columns = self.dataframe.columns
        for col in self.feature_columns:
            if col not in existing_columns:
                raise ValueError(f"Expected column '{col}' not found!")
        return self

    def check_no_extra_columns(self) -> 'DataFrameChecker':
        """
        Verify the DataFrame does not contain unexpected columns.
        Time-related columns are allowed but will be dropped later.

        Raises:
            ValueError: If unexpected columns are present.

        Returns:
            DataFrameChecker: Returns self to allow method chaining.
        """
        allowed_columns = set(self.feature_columns)
        extra_columns = []
        for col in self.dataframe.columns:
            if col not in allowed_columns and not _is_time_column(col):
                extra_columns.append(col)
        if extra_columns:
            raise ValueError(
                f'Unexpected columns found: {extra_columns}. '
                f'Only feature columns {self.feature_columns} and optional time-related columns are allowed.'
            )
        return self

    def convert_feature_columns_to_float(self) -> 'DataFrameChecker':
        """
        Convert only feature columns to float64 datatype.

        This method attempts to convert each feature column to float64. It handles:
        - Integer types (int32, int64)
        - String values that can be converted to numbers
        - Mixed types within a column

        Non-feature columns are not touched.

        Raises:
            ValueError: If any feature column cannot be converted to float.

        Returns:
            DataFrameChecker: Returns self to allow method chaining.
        """
        for column in self.feature_columns:
            if self.dataframe[column].dtype != np.float64:
                try:
                    self.dataframe[column] = pd.to_numeric(
                        self.dataframe[column], errors='raise'
                    ).astype(np.float64)
                except (ValueError, TypeError) as e:
                    raise ValueError(
                        f'Feature column {column} cannot be converted to float: {str(e)}'
                    )
        return self

    def fill_na_values(self) -> 'DataFrameChecker':
        """
        Fill null values in feature columns with zero.

        Returns:
            DataFrameChecker: Returns self to allow method chaining.
        """
        self.dataframe[self.feature_columns] = self.dataframe[
            self.feature_columns
        ].fillna(0)
        return self

    def check_positive_values(self) -> 'DataFrameChecker':
        """
        Check if all feature columns have only non-negative values.

        Raises:
            ValueError: If any feature column contains negative values.

        Returns:
            DataFrameChecker: Returns self to allow method chaining.
        """
        if (self.dataframe[self.feature_columns] < 0).any().any():
            raise ValueError('The DataFrame contains negative values!')
        return self

    def get_dataframe(self) -> pd.DataFrame:
        """
        Get the processed pandas DataFrame.

        Returns:
            pd.DataFrame: The validated and transformed pandas DataFrame.
        """
        return self.dataframe

    def pipeline_checker(self) -> pd.DataFrame:
        """
        Execute a series of checks and transformations on the DataFrame.

        Pipeline order:
        1. Check if DataFrame is empty
        2. Check for unexpected columns (only features + time-related allowed)
        3. Drop all time-related columns (no validation)
        4. Check that all expected feature columns exist
        5. Convert only feature columns to float
        6. Fill NA values in feature columns with 0
        7. Check feature columns for non-negative values

        Returns:
            pd.DataFrame: The validated and transformed pandas DataFrame.
        """
        self.check_empty_dataframe()
        self.check_no_extra_columns()
        self.drop_time_columns()
        self.check_expected_columns()
        self.convert_feature_columns_to_float()
        self.fill_na_values()
        self.check_positive_values()

        return self.get_dataframe()

    @staticmethod
    def _log_failure(e: Exception) -> None:
        """
        Log the exception to a failure log file.

        This function writes details of the provided exception 'e' to a
        file named 'failure.log' located in the 'logs' directory. If the file
        or directory does not exist, it will be created.

        Parameters:
        - e (Exception): The exception instance to be logged.

        Returns:
        None

        Example:
        >>> try:
        ...     1/0
        ... except Exception as ex:
        ...     DataFrameChecker._log_failure(ex)
        """
        import os

        LOG_DUMP_PATH = 'logs/failure.log'
        os.makedirs(os.path.dirname(LOG_DUMP_PATH), exist_ok=True)

        with open(LOG_DUMP_PATH, 'a') as fLog:
            fLog.write(f'{datetime.datetime.now()} - Failure: {str(e)}\n')


def preprocess_input_data(
    dataframe: pd.DataFrame,
    feature_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Unified entry point for preprocessing input data from all sources.

    This function serves as the single entry point for:
    - JSON API single prediction requests (/predict)
    - JSON API batch prediction requests (/predict_batch)
    - File upload requests (/process_data)
    - File path prediction requests (/predict_path)

    It first normalizes column names, then applies the standard validation
    and transformation pipeline using DataFrameChecker.

    Column normalization includes:
    - Stripping whitespace from column names
    - Converting column names to lowercase
    - Recognizing time-related column variants and normalizing them

    Args:
        dataframe (pd.DataFrame): Input DataFrame from any source.
        feature_columns (List[str], optional): List of feature column names.
            Defaults to DataFrameChecker.DEFAULT_FEATURE_COLUMNS.

    Returns:
        pd.DataFrame: The validated and transformed DataFrame ready for prediction.

    Raises:
        ValueError: If any validation step fails.

    Example:
        >>> df = pd.DataFrame({"Vibration_X": [1], "Vibration_Y": [2], "Vibration_Z": [3]})
        >>> result = preprocess_input_data(df)
        >>> result.columns
        Index(['vibration_x', 'vibration_y', 'vibration_z'], dtype='object')
    """
    normalized_df = normalize_column_names(dataframe, feature_columns=feature_columns)
    checker = DataFrameChecker(normalized_df, feature_columns=feature_columns)
    return checker.pipeline_checker()
