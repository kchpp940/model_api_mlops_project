from typing import Dict, List, Optional

from pydantic import BaseModel


class ColumnStats(BaseModel):
    """
    Statistical summary for a single feature column.

    Attributes:
        min (float): Minimum value of the column.
        max (float): Maximum value of the column.
        mean (float): Mean value of the column.
    """

    min: float
    max: float
    mean: float


class SinglePrediction(BaseModel):
    """
    Single prediction result with interpretation.

    Attributes:
        predicted_class (int): Raw predicted class value (-1 or 1).
        interpretation (str): Human-readable interpretation of the prediction.
    """

    predicted_class: int
    interpretation: str


class DataInput(BaseModel):
    """
    Model class for vibration data input.

    Attributes:
        vibration_x (float): Vibration value along the X-axis.
        vibration_y (float): Vibration value along the Y-axis.
        vibration_z (float): Vibration value along the Z-axis.
    """

    vibration_x: float
    vibration_y: float
    vibration_z: float


class FeatureSummary(BaseModel):
    """
    Safe summary of input features without exposing raw sample values.

    Attributes:
        row_count (int): Number of rows in the input data.
        feature_count (int): Number of input features.
        feature_names (List[str]): List of feature names.
        column_stats (Dict[str, ColumnStats]): Statistical summary for each column.
    """

    row_count: int
    feature_count: int
    feature_names: List[str]
    column_stats: Dict[str, ColumnStats]


class PredictionResponse(BaseModel):
    """
    Enhanced response model for single prediction endpoints.

    Attributes:
        status (str): Status of the prediction request.
        predicted_class (str): Raw predicted class value (-1 or 1).
        interpretation (str): Human-readable interpretation of the prediction.
        input_summary (FeatureSummary): Summary of input features.
        pipeline_version (str): Version of the pipeline configuration used.
        prediction_source (str): Source of the prediction (single).
    """

    status: str
    predicted_class: str
    interpretation: str
    input_summary: FeatureSummary
    pipeline_version: str
    prediction_source: str


class BatchPredictionResponse(BaseModel):
    """
    Enhanced response model for batch prediction endpoints.

    Attributes:
        status (str): Status of the prediction request.
        predictions (List[SinglePrediction]): List of prediction results, each with class and interpretation.
        interpretation (str): Human-readable summary interpretation of batch predictions.
        input_summary (FeatureSummary): Summary of input features.
        pipeline_version (str): Version of the pipeline configuration used.
        prediction_source (str): Source of the prediction (batch, path).
        total_count (int): Total number of predictions.
        abnormal_count (int): Number of abnormal predictions (-1).
        normal_count (int): Number of normal predictions (1).
    """

    status: str
    predictions: List[SinglePrediction]
    interpretation: str
    input_summary: FeatureSummary
    pipeline_version: str
    prediction_source: str
    total_count: int
    abnormal_count: int
    normal_count: int
