from typing import List

import numpy as np
import pandas as pd


EXPECTED_COLUMNS = ['vibration_x', 'vibration_y', 'vibration_z']


def validate_schema(
    dataframe: pd.DataFrame, expected_columns: List[str] = None
) -> pd.DataFrame:
    expected_columns = expected_columns or EXPECTED_COLUMNS

    if dataframe.empty:
        raise ValueError('The DataFrame is empty!')

    existing_columns = dataframe.columns
    for col in expected_columns:
        if col not in existing_columns:
            raise ValueError(f"Expected column '{col}' not found!")

    return dataframe


def normalize_input(
    dataframe: pd.DataFrame,
    feature_columns: List[str] = None
) -> pd.DataFrame:
    feature_columns = feature_columns or EXPECTED_COLUMNS

    if 'time' in dataframe.columns:
        dataframe = dataframe.drop(columns=['time'])

    dataframe[feature_columns] = dataframe[feature_columns].fillna(0)
    return dataframe


def validate_values(dataframe: pd.DataFrame) -> pd.DataFrame:
    if (dataframe < 0).any().any():
        raise ValueError('The DataFrame contains negative values!')

    for column in dataframe.columns:
        if dataframe[column].dtype != np.float64:
            raise ValueError(
                f'Column {column} does not have float datatype!'
            )

    return dataframe
