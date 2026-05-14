import os
import tempfile
from typing import List

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse

from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.feature_engineering_predict import FeatureEngPredict
from api_mlops_project.pipeline_utils import PipelineCreator
from api_mlops_project.shape import (
    DataInput,
    ErrorCode,
    build_error_response,
)

app = FastAPI()

CONFIG_PATH = 'artifacts/pipeline.jsonc'
DATA_PATH = 'data/dataset.parquet'


class APIError(Exception):
    """
    Custom exception for API errors with standardized structure.
    """

    def __init__(
        self,
        code: str,
        message: str,
        source: str,
        status_code: int = 400,
    ):
        self.code = code
        self.message = message
        self.source = source
        self.status_code = status_code
        super().__init__(message)


@app.exception_handler(APIError)
async def api_error_handler(request: Request, exc: APIError):
    """
    Exception handler for APIError, returns standardized JSON response.
    """
    status_code, error_content = build_error_response(
        code=exc.code,
        message=exc.message,
        source=exc.source,
        status_code=exc.status_code,
    )
    return JSONResponse(status_code=status_code, content=error_content)


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """
    Fallback exception handler for unhandled exceptions.
    """
    status_code, error_content = build_error_response(
        code=ErrorCode.UNKNOWN_ERROR,
        message=str(exc),
        source='api_error_handler',
        status_code=500,
    )
    return JSONResponse(status_code=status_code, content=error_content)


def _handle_dataframe_error(exc: Exception, source: str) -> APIError:
    """
    Convert DataFrameChecker exceptions to APIError.
    """
    error_msg = str(exc).lower()

    if 'empty' in error_msg:
        return APIError(
            code=ErrorCode.EMPTY_DATA,
            message=str(exc),
            source=source,
        )
    elif 'not found' in error_msg or 'missing' in error_msg:
        return APIError(
            code=ErrorCode.MISSING_COLUMN,
            message=str(exc),
            source=source,
        )
    elif 'negative' in error_msg:
        return APIError(
            code=ErrorCode.NEGATIVE_VALUES,
            message=str(exc),
            source=source,
        )
    elif 'datatype' in error_msg or 'float' in error_msg:
        return APIError(
            code=ErrorCode.INVALID_DATATYPE,
            message=str(exc),
            source=source,
        )
    else:
        return APIError(
            code=ErrorCode.VALIDATION_ERROR,
            message=str(exc),
            source=source,
        )


@app.get('/get_data')
def get_data():
    """
    Retrieve and return the original data from a predefined dataset file.

    This endpoint fetches data from the specified dataset file and returns it
    in a dictionary format. It uses the DataLoader to read the dataset and
    checks for any potential issues, such as an empty DataFrame or loading errors.

    Returns:
        dict: A dictionary representation of the original DataFrame from the dataset.
            The returned dictionary is structured such that column names from the DataFrame
            are keys, and the associated data are the corresponding values.

    Raises:
        APIError: Raised in the following scenarios:
            - If there's an issue loading the dataset.
            - If the loaded DataFrame is either empty or None.

    Example:
        Response:
        {
            "column1": [value1, value2, ...],
            "column2": [value1, value2, ...],
            ...
        }
    """
    source = '/get_data'
    try:
        dataframe = DataLoader.read_data_dataframe(DATA_PATH)
        if dataframe is None or dataframe.empty:
            error_msg = 'DataFrame is empty or None!'
            DataFrameChecker._log_failure(error_msg)
            raise APIError(
                code=ErrorCode.EMPTY_DATA,
                message=error_msg,
                source=source,
            )
        return JSONResponse(content=dataframe.to_dict())
    except APIError:
        raise
    except Exception as e:
        DataFrameChecker._log_failure(str(e))
        raise APIError(
            code=ErrorCode.FILE_READ_ERROR,
            message=str(e),
            source=source,
        )


@app.post('/process_data')
async def process_data(file: UploadFile = File(...)):
    """
    Endpoint to process data from an uploaded file.

    Args:
        file (UploadFile): The uploaded file containing the data.

    Returns:
        dict: Processed DataFrame output.
    """
    source = '/process_data'
    temp_filename = None
    try:
        # Obtendo o nome e a extensão do arquivo
        _, file_extension = os.path.splitext(file.filename)

        # Criando o arquivo temporário com a extensão original
        with tempfile.NamedTemporaryFile(
            suffix=file_extension, delete=False
        ) as temp:
            temp.write(file.file.read())
            temp_filename = temp.name

        # Assuming the uploaded file contains the same data as in DATA_PATH
        dataframe = DataLoader.read_data_dataframe(temp_filename)
        if dataframe is None or dataframe.empty:
            error_msg = 'DataFrame is empty or None!'
            DataFrameChecker._log_failure(error_msg)
            raise APIError(
                code=ErrorCode.EMPTY_DATA,
                message=error_msg,
                source=source,
            )

        checker = DataFrameChecker(dataframe)
        try:
            dataframe_input = checker.pipeline_checker()
        except Exception as e:
            raise _handle_dataframe_error(e, source)

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            CONFIG_PATH
        )
        if pipeline_transform is None:
            error_msg = 'Pipeline creation failed!'
            DataFrameChecker._log_failure(error_msg)
            raise APIError(
                code=ErrorCode.PIPELINE_LOAD_FAILED,
                message=error_msg,
                source=source,
            )

        model_predict, dataframe_output = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )

        os.remove(temp_filename)

        return {
            'predictions': model_predict.tolist(),
            # "dataframe_output": dataframe_output.to_dict()
        }
    except APIError:
        if temp_filename and os.path.exists(temp_filename):
            os.remove(temp_filename)
        raise
    except Exception as e:
        if temp_filename and os.path.exists(temp_filename):
            os.remove(temp_filename)
        DataFrameChecker._log_failure(str(e))
        raise APIError(
            code=ErrorCode.FILE_READ_ERROR,
            message=str(e),
            source=source,
        )


@app.post('/predict')
async def predict(request: Request):
    """
    Endpoint to make predictions based on the provided data in the request body.

    The expected request body should contain a JSON representation of the input data.

    Returns:
        dict: A dictionary containing the status and the predicted class.
            Example:
            {
                "status": "success",
                "predicted_class": "..."
            }

    Raises:
        APIError: If there is an issue during the prediction process or data processing.
    """
    source = '/predict'
    try:
        # Convertendo o modelo Pydantic em um DataFrame
        json_data = await request.json()
        dataframe = pd.DataFrame(json_data, index=[0])

        # Processando o dataframe como antes
        checker = DataFrameChecker(dataframe)
        try:
            dataframe_input = checker.pipeline_checker()
        except Exception as e:
            raise _handle_dataframe_error(e, source)

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            CONFIG_PATH
        )
        if pipeline_transform is None:
            error_msg = 'Pipeline creation failed!'
            DataFrameChecker._log_failure(error_msg)
            raise APIError(
                code=ErrorCode.PIPELINE_LOAD_FAILED,
                message=error_msg,
                source=source,
            )

        model_predict, _ = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )

        return JSONResponse(
            {'status': 'success', 'predicted_class': f'{model_predict[0]}'}
        )
    except APIError:
        raise
    except Exception as e:
        DataFrameChecker._log_failure(str(e))
        raise APIError(
            code=ErrorCode.VALIDATION_ERROR,
            message=str(e),
            source=source,
        )


@app.post('/predict_batch')
async def predict_batch(request: Request):
    """
    Endpoint to make batch predictions based on the provided data.

    Args:
        request (Request): FastAPI request object containing the payload.

    Returns:
        dict: A dictionary containing the status of the prediction and the predicted class.
            Example:
            {
                "status": "success",
                "predicted_class": "..."
            }

    Raises:
        APIError: If there is an issue during the prediction process or data processing.
    """
    source = '/predict_batch'
    try:
        json_data = await request.json()
        dataframe = pd.DataFrame(json_data)

        checker = DataFrameChecker(dataframe)
        try:
            dataframe_input = checker.pipeline_checker()
        except Exception as e:
            raise _handle_dataframe_error(e, source)

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            CONFIG_PATH
        )
        if pipeline_transform is None:
            error_msg = 'Pipeline creation failed!'
            DataFrameChecker._log_failure(error_msg)
            raise APIError(
                code=ErrorCode.PIPELINE_LOAD_FAILED,
                message=error_msg,
                source=source,
            )

        _, dataframe_output = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )

        return JSONResponse(
            {
                'status': 'success',
                'predicted_class': dataframe_output['svm_predict'].to_json(
                    orient='records'
                ),
            }
        )
    except APIError:
        raise
    except Exception as e:
        DataFrameChecker._log_failure(str(e))
        raise APIError(
            code=ErrorCode.VALIDATION_ERROR,
            message=str(e),
            source=source,
        )


@app.post('/predict_path')
async def predict_path():
    """
    Endpoint to make predictions using the provided data from request body.

    Returns:
        dict: Predicted values from the model.
    """
    source = '/predict_path'
    DATA_PATH = 'data/dataset.parquet'

    try:
        dataframe = DataLoader.read_data_dataframe(DATA_PATH)
        if dataframe is None or dataframe.empty:
            error_msg = 'DataFrame is empty or None!'
            DataFrameChecker._log_failure(error_msg)
            raise APIError(
                code=ErrorCode.EMPTY_DATA,
                message=error_msg,
                source=source,
            )

        checker = DataFrameChecker(dataframe)
        try:
            dataframe_input = checker.pipeline_checker()
        except Exception as e:
            raise _handle_dataframe_error(e, source)

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            CONFIG_PATH
        )
        if pipeline_transform is None:
            error_msg = 'Pipeline creation failed!'
            DataFrameChecker._log_failure(error_msg)
            raise APIError(
                code=ErrorCode.PIPELINE_LOAD_FAILED,
                message=error_msg,
                source=source,
            )

        _, dataframe_output = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )

        return JSONResponse(
            {
                'status': 'success',
                'predicted_class': dataframe_output['svm_predict'].to_json(
                    orient='records'
                ),
            }
        )
    except APIError:
        raise
    except Exception as e:
        DataFrameChecker._log_failure(str(e))
        raise APIError(
            code=ErrorCode.FILE_READ_ERROR,
            message=str(e),
            source=source,
        )


if __name__ == '__main__':

    uvicorn.run(app, host='0.0.0.0', port=8000)
