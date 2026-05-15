import os
import tempfile
from typing import List

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.pipeline_utils import PipelineCreator
from api_mlops_project.shape import DataInput


def _get_project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _get_absolute_path(relative_path: str) -> str:
    return os.path.normpath(os.path.join(_get_project_root(), relative_path))


app = FastAPI()

CONFIG_PATH = _get_absolute_path('artifacts/pipeline.jsonc')
DATA_PATH = _get_absolute_path('data/dataset.parquet')

pipeline_transform = None
pipeline_error = None


@app.on_event('startup')
def initialize_pipeline():
    global pipeline_transform, pipeline_error
    try:
        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            CONFIG_PATH, base_dir=_get_project_root()
        )
    except Exception as e:
        pipeline_transform = None
        pipeline_error = str(e)


@app.get('/data')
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
        HTTPException: Raised in the following scenarios:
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
    try:
        dataframe = DataLoader.read_data_dataframe(DATA_PATH)
        if dataframe is None or dataframe.empty:
            e = 'DataFrame is empty or None!'
            DataFrameChecker._log_failure(e)
            raise ValueError(e)
        return JSONResponse(content=dataframe.to_dict())
    except Exception as e:
        return HTTPException(detail=str(e), status_code=400)


def _check_pipeline_ready():
    if pipeline_transform is None:
        error_msg = (
            "Prediction pipeline is not available. "
            + (pipeline_error if pipeline_error else "Pipeline failed to initialize.")
        )
        raise HTTPException(detail=error_msg, status_code=503)


def _predict_with_pipeline(dataframe_input):
    _check_pipeline_ready()

    feature_pipeline = PipelineCreator.create_partial_pipeline(pipeline_transform)
    engineered_features = feature_pipeline.transform(dataframe_input)

    model_step = PipelineCreator.get_model_step(pipeline_transform)
    _, model = model_step
    model_predict = model.predict(engineered_features)

    return model_predict


@app.post('/process_data')
async def process_data(file: UploadFile = File(...)):
    """
    Endpoint to process data from an uploaded file.

    Args:
        file (UploadFile): The uploaded file containing the data.

    Returns:
        dict: Processed DataFrame output.
    """
    try:
        _, file_extension = os.path.splitext(file.filename)

        with tempfile.NamedTemporaryFile(
            suffix=file_extension, delete=False
        ) as temp:
            temp.write(file.file.read())
            temp_filename = temp.name

        dataframe = DataLoader.read_data_dataframe(temp_filename)
        if dataframe is None or dataframe.empty:
            raise ValueError('DataFrame is empty or None!')

        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        model_predict = _predict_with_pipeline(dataframe_input)

        os.remove(temp_filename)

        return {
            'predictions': model_predict.tolist(),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(detail=str(e), status_code=400)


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
        HTTPException: If there is an issue during the prediction process or data processing.
    """
    try:
        json_data = await request.json()
        dataframe = pd.DataFrame(json_data, index=[0])

        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        model_predict = _predict_with_pipeline(dataframe_input)

        return JSONResponse(
            {'status': 'success', 'predicted_class': f'{model_predict[0]}'}
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(detail=str(e), status_code=400)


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
        HTTPException: If there is an issue during the prediction process or data processing.
    """
    try:
        json_data = await request.json()
        dataframe = pd.DataFrame(json_data)

        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        model_predict = _predict_with_pipeline(dataframe_input)

        dataframe_output = dataframe_input.copy()
        dataframe_output['svm_predict'] = model_predict

        return JSONResponse(
            {
                'status': 'success',
                'predicted_class': dataframe_output['svm_predict'].to_json(
                    orient='records'
                ),
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(detail=str(e), status_code=400)


@app.post('/predict_path')
async def predict_path():
    """
    Endpoint to make predictions using the provided data from request body.

    Returns:
        dict: Predicted values from the model.
    """
    try:
        dataframe = DataLoader.read_data_dataframe(DATA_PATH)
        if dataframe is None or dataframe.empty:
            raise ValueError('DataFrame is empty or None!')

        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        model_predict = _predict_with_pipeline(dataframe_input)

        dataframe_output = dataframe_input.copy()
        dataframe_output['svm_predict'] = model_predict

        return JSONResponse(
            {
                'status': 'success',
                'predicted_class': dataframe_output['svm_predict'].to_json(
                    orient='records'
                ),
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        DataFrameChecker._log_failure(e)
        raise HTTPException(detail=str(e), status_code=400)


if __name__ == '__main__':

    uvicorn.run(app, host='0.0.0.0', port=8000)
