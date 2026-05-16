from typing import List, Optional

from pydantic import BaseModel, Field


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


class PredictRequest(BaseModel):
    """
    Request model for single prediction with optional model selection.

    Attributes:
        data (DataInput): The vibration data for prediction.
        model_name (Optional[str]): Name of the model to use. If not provided,
            uses the default model.
    """

    data: DataInput
    model_name: Optional[str] = Field(
        default=None,
        description="Optional model name. Uses default model if not specified.",
    )


class PredictBatchRequest(BaseModel):
    """
    Request model for batch predictions with optional model selection.

    Attributes:
        data (List[DataInput]): List of vibration data records for batch prediction.
        model_name (Optional[str]): Name of the model to use. If not provided,
            uses the default model.
    """

    data: List[DataInput]
    model_name: Optional[str] = Field(
        default=None,
        description="Optional model name. Uses default model if not specified.",
    )


class PredictPathRequest(BaseModel):
    """
    Request model for path-based predictions with optional model selection.

    Attributes:
        model_name (Optional[str]): Name of the model to use. If not provided,
            uses the default model.
    """

    model_name: Optional[str] = Field(
        default=None,
        description="Optional model name. Uses default model if not specified.",
    )


class ModelInfo(BaseModel):
    """
    Model information for registration response.

    Attributes:
        model_name (str): Name of the registered model.
        config_path (str): Path to the pipeline configuration file.
        description (Optional[str]): Optional description of the model.
    """

    model_name: str
    config_path: str
    description: Optional[str] = None
