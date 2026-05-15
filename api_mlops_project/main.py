import asyncio
import os
import tempfile
from typing import List

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from api_mlops_project.batch_jobs import JobStatus, job_store, process_batch_job
from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.feature_engineering_predict import FeatureEngPredict
from api_mlops_project.pipeline_utils import PipelineCreator
from api_mlops_project.shape import DataInput

app = FastAPI()

CONFIG_PATH = 'artifacts/pipeline.jsonc'
DATA_PATH = 'data/dataset.parquet'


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
            DataFrameChecker._log_failure(e)
            raise ValueError('DataFrame is empty or None!')

        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            CONFIG_PATH
        )
        if pipeline_transform is None:
            DataFrameChecker._log_failure(e)
            raise ValueError('Pipeline creation failed!')

        model_predict, dataframe_output = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )

        os.remove(temp_filename)

        return {
            'predictions': model_predict.tolist(),
            # "dataframe_output": dataframe_output.to_dict()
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
        # Convertendo o modelo Pydantic em um DataFrame
        json_data = await request.json()
        dataframe = pd.DataFrame(json_data, index=[0])

        # Processando o dataframe como antes
        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            CONFIG_PATH
        )
        if pipeline_transform is None:
            DataFrameChecker._log_failure(e)
            raise ValueError('Pipeline creation failed!')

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
    Endpoint to submit batch prediction job.

    Args:
        request (Request): FastAPI request object containing the payload.
            Expected format: List of dictionaries with vibration_x, vibration_y, vibration_z fields.

    Returns:
        dict: A dictionary containing the job_id and status.
            Example:
            {
                "job_id": "uuid",
                "status": "pending"
            }

    Raises:
        HTTPException: If input data is empty or invalid.
    """
    try:
        json_data = await request.json()

        if not json_data:
            raise ValueError('Empty input data. Please provide a non-empty list of records.')

        if not isinstance(json_data, list):
            raise ValueError('Input data must be a list of records.')

        total_count = len(json_data)
        job_id = job_store.create_job(total_count)

        asyncio.create_task(process_batch_job(job_id, json_data))

        return JSONResponse(
            {
                'job_id': job_id,
                'status': JobStatus.PENDING,
                'message': 'Batch prediction job submitted successfully.',
            }
        )
    except Exception as e:
        raise HTTPException(detail=str(e), status_code=400)


@app.get('/jobs/{job_id}')
async def get_job_result(job_id: str):
    """
    Endpoint to query the status and result of a batch prediction job.

    Args:
        job_id (str): The job identifier returned by /predict_batch.

    Returns:
        dict: Job information including status, counts, result, and error if any.
            Example (pending):
            {
                "job_id": "uuid",
                "status": "pending",
                "total_count": 100,
                "success_count": 0,
                "fail_count": 0,
                "created_at": "...",
                "started_at": null,
                "completed_at": null,
                "result": null,
                "error": null
            }

            Example (completed):
            {
                "job_id": "uuid",
                "status": "completed",
                "total_count": 100,
                "success_count": 98,
                "fail_count": 2,
                "created_at": "...",
                "started_at": "...",
                "completed_at": "...",
                "result": {
                    "status": "success",
                    "total_count": 100,
                    "abnormal_count": 5,
                    "normal_count": 95,
                    "input_summary": {
                        "total_records": 100,
                        "columns": ["vibration_x", "vibration_y", "vibration_z"],
                        "vibration_x": {"min": 0.1, "max": 5.2, "mean": 2.1},
                        "vibration_y": {"min": 0.2, "max": 4.8, "mean": 1.9},
                        "vibration_z": {"min": 0.0, "max": 3.9, "mean": 1.5}
                    },
                    "pipeline_version": "1.0.0",
                    "prediction_source": "batch",
                    "predictions": [
                        {
                            "predicted_class": 1,
                            "interpretation": "Normal. Max vibration axis value: 2.3000."
                        },
                        {
                            "predicted_class": -1,
                            "interpretation": "Anomaly detected. Max vibration axis value: 1.2000."
                        },
                        ...
                    ]
                },
                "error": null
            }

            Example (failed):
            {
                "job_id": "uuid",
                "status": "failed",
                "total_count": 100,
                "success_count": 0,
                "fail_count": 0,
                "created_at": "...",
                "started_at": "...",
                "completed_at": "...",
                "result": null,
                "error": "Error message describing the failure"
            }

    Raises:
        HTTPException: If the job_id is not found.
    """
    job = job_store.get_job(job_id)
    if job is None:
        raise HTTPException(detail=f'Job {job_id} not found.', status_code=404)

    return JSONResponse(job)


@app.post('/predict_path')
async def predict_path():
    """
    Endpoint to make predictions using the provided data from request body.

    Returns:
        dict: Predicted values from the model.
    """
    DATA_PATH = 'data/dataset.parquet'

    try:
        dataframe = DataLoader.read_data_dataframe(DATA_PATH)
        if dataframe is None or dataframe.empty:
            raise ValueError('DataFrame is empty or None!')

        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            CONFIG_PATH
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
        )  # This assumes the _log_failure method is static or class-based.
        raise HTTPException(detail=str(e), status_code=400)


if __name__ == '__main__':

    uvicorn.run(app, host='0.0.0.0', port=8000)
