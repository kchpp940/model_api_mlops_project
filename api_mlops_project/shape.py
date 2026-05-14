from typing import Optional

from pydantic import BaseModel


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


class ErrorDetails(BaseModel):
    """
    Model for error response details.

    Attributes:
        code (str): Error code.
        message (str): Human-readable error message.
        source (str): Source of the error (e.g., endpoint name, module name).
    """

    code: str
    message: str
    source: str


class ErrorResponse(BaseModel):
    """
    Standard error response model.

    Attributes:
        error (ErrorDetails): Error details object.
    """

    error: ErrorDetails


class ErrorCode:
    """
    Constants for error codes.
    """

    EMPTY_DATA = 'EMPTY_DATA'
    MISSING_COLUMN = 'MISSING_COLUMN'
    NEGATIVE_VALUES = 'NEGATIVE_VALUES'
    INVALID_DATATYPE = 'INVALID_DATATYPE'
    PIPELINE_LOAD_FAILED = 'PIPELINE_LOAD_FAILED'
    FILE_READ_ERROR = 'FILE_READ_ERROR'
    VALIDATION_ERROR = 'VALIDATION_ERROR'
    UNKNOWN_ERROR = 'UNKNOWN_ERROR'


def build_error_response(
    code: str,
    message: str,
    source: str,
    status_code: int = 400,
) -> tuple[int, dict]:
    """
    Build a standardized error response.

    Args:
        code (str): Error code from ErrorCode.
        message (str): Human-readable error message.
        source (str): Source of the error.
        status_code (int): HTTP status code, default 400.

    Returns:
        tuple[int, dict]: HTTP status code and error response dictionary.
    """
    return status_code, {
        'error': {
            'code': code,
            'message': message,
            'source': source,
        }
    }
