import logging
import os
import tempfile
from typing import List

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from api_mlops_project.config import get_config, get_state
from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.feature_engineering_predict import FeatureEngPredict
from api_mlops_project.pipeline_utils import PipelineCreator
from api_mlops_project.shape import DataInput
from api_mlops_project.startup_checks import run_startup_checks

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)

app = FastAPI()

config = get_config()
state = get_state()


@app.on_event('startup')
async def startup_event():
    logger.info('Starting application and running pre-flight checks...')
    report = run_startup_checks(config)
    if not report.overall_passed:
        logger.error(
            f'Startup checks failed: {report.get_failure_summary()}'
        )
        logger.error('Application may not function correctly.')
    else:
        logger.info('Application started successfully.')


@app.get('/health')
def health_check():
    """
    Health check endpoint that returns the status of startup pre-flight checks.

    Returns:
        dict: Health status including overall pass/fail and detailed check results.
    """
    health_data = state.health_status()
    status_code = 200 if health_data['overall_passed'] else 503
    return JSONResponse(status_code=status_code, content=health_data)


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
        dataframe = DataLoader.read_data_dataframe(config.data_path)
        if dataframe is None or dataframe.empty:
            e = 'DataFrame is empty or None!'
            DataFrameChecker._log_failure(e)
            raise ValueError(e)
        return JSONResponse(content=dataframe.to_dict())
    except Exception as e:
        return HTTPException(detail=str(e), status_code=400)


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
            err_msg = 'DataFrame is empty or None!'
            DataFrameChecker._log_failure(err_msg)
            raise ValueError(err_msg)

        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            config.config_path
        )
        if pipeline_transform is None:
            err_msg = 'Pipeline creation failed!'
            DataFrameChecker._log_failure(err_msg)
            raise ValueError(err_msg)

        model_predict, dataframe_output = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )

        os.remove(temp_filename)

        return {
            'predictions': model_predict.tolist(),
        }
    except Exception as e:
        return HTTPException(detail=str(e), status_code=400)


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

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            config.config_path
        )
        if pipeline_transform is None:
            err_msg = 'Pipeline creation failed!'
            DataFrameChecker._log_failure(err_msg)
            raise ValueError(err_msg)

        model_predict, _ = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )

        return JSONResponse(
            {'status': 'success', 'predicted_class': f'{model_predict[0]}'}
        )
    except Exception as e:
        return HTTPException(detail=str(e), status_code=400)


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

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            config.config_path
        )
        if pipeline_transform is None:
            err_msg = 'Pipeline creation failed!'
            DataFrameChecker._log_failure(err_msg)
            raise ValueError(err_msg)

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
        dataframe = DataLoader.read_data_dataframe(config.data_path)
        if dataframe is None or dataframe.empty:
            raise ValueError('DataFrame is empty or None!')

        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            config.config_path
        )
        if pipeline_transform is None:
            raise ValueError('Pipeline creation failed!')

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
    except Exception as e:
        DataFrameChecker._log_failure(
            e
        )
        raise HTTPException(detail=str(e), status_code=400)


if __name__ == '__main__':
    uvicorn.run(app, host=config.host, port=config.port)
