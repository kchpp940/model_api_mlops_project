import os
import tempfile
from typing import List

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.feature_engineering_predict import FeatureEngPredict
from api_mlops_project.pipeline_utils import PipelineCreator
from api_mlops_project.shape import (
    BatchPredictionResponse,
    DataInput,
    FeatureSummary,
    PredictionResponse,
    SinglePrediction,
)

app = FastAPI()

CONFIG_PATH = 'artifacts/pipeline.jsonc'
DATA_PATH = 'data/dataset.parquet'


def get_prediction_interpretation(predicted_class: int) -> str:
    """
    Get human-readable interpretation of the predicted class.

    Args:
        predicted_class (int): The raw prediction value (-1 or 1).

    Returns:
        str: "异常" for -1, "正常" for 1.
    """
    return '异常' if predicted_class == -1 else '正常'


def build_feature_summary(dataframe: pd.DataFrame) -> FeatureSummary:
    """
    Build a safe summary of input features from a DataFrame.
    Only includes row count, feature count, feature names, and column statistics.

    Args:
        dataframe (pd.DataFrame): Input DataFrame containing features.

    Returns:
        FeatureSummary: Safe summary of input features.
    """
    feature_names = list(dataframe.columns)
    column_stats = {}

    for col in feature_names:
        column_stats[col] = {
            'min': float(dataframe[col].min()),
            'max': float(dataframe[col].max()),
            'mean': float(dataframe[col].mean()),
        }

    return FeatureSummary(
        row_count=len(dataframe),
        feature_count=len(feature_names),
        feature_names=feature_names,
        column_stats=column_stats,
    )


def build_prediction_response(
    predicted_class: str,
    dataframe: pd.DataFrame,
    prediction_source: str,
    pipeline_version: str,
) -> dict:
    """
    Build the enhanced prediction response dictionary.

    Args:
        predicted_class (str): Raw predicted class value.
        dataframe (pd.DataFrame): Input DataFrame for feature summary.
        prediction_source (str): Source of prediction (single).
        pipeline_version (str): Version of the pipeline configuration.

    Returns:
        dict: Enhanced prediction response.
    """
    predicted_int = int(float(predicted_class))
    feature_summary = build_feature_summary(dataframe)

    return PredictionResponse(
        status='success',
        predicted_class=predicted_class,
        interpretation=get_prediction_interpretation(predicted_int),
        input_summary=feature_summary,
        pipeline_version=pipeline_version,
        prediction_source=prediction_source,
    ).model_dump()


def build_batch_prediction_response(
    predicted_classes: List[int],
    dataframe: pd.DataFrame,
    prediction_source: str,
    pipeline_version: str,
) -> dict:
    """
    Build the enhanced batch prediction response dictionary.

    Args:
        predicted_classes (List[int]): List of raw predicted class values.
        dataframe (pd.DataFrame): Input DataFrame for feature summary.
        prediction_source (str): Source of prediction (batch, path).
        pipeline_version (str): Version of the pipeline configuration.

    Returns:
        dict: Enhanced batch prediction response.
    """
    total_count = len(predicted_classes)
    abnormal_count = sum(1 for p in predicted_classes if p == -1)
    normal_count = total_count - abnormal_count
    feature_summary = build_feature_summary(dataframe)

    predictions = [
        SinglePrediction(
            predicted_class=p,
            interpretation=get_prediction_interpretation(p),
        ).model_dump()
        for p in predicted_classes
    ]

    interpretation = (
        f'共 {total_count} 条记录，'
        f'其中 {abnormal_count} 条异常，{normal_count} 条正常'
    )

    return BatchPredictionResponse(
        status='success',
        predictions=predictions,
        interpretation=interpretation,
        input_summary=feature_summary,
        pipeline_version=pipeline_version,
        prediction_source=prediction_source,
        total_count=total_count,
        abnormal_count=abnormal_count,
        normal_count=normal_count,
    ).model_dump()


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
        dict: A dictionary containing the status, predicted class, interpretation,
            input feature summary, pipeline version, and prediction source.
            Example:
            {
                "status": "success",
                "predicted_class": "1",
                "interpretation": "正常",
                "input_summary": {
                    "feature_count": 3,
                    "feature_names": ["vibration_x", "vibration_y", "vibration_z"],
                    "sample_values": {"vibration_x": 0.1, "vibration_y": 0.2, "vibration_z": 0.3}
                },
                "pipeline_version": "1.0.0",
                "prediction_source": "single"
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
            CONFIG_PATH
        )
        if pipeline_transform is None:
            raise ValueError('Pipeline creation failed!')

        model_predict, _ = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )

        pipeline_version = PipelineCreator.get_pipeline_version(CONFIG_PATH)
        response = build_prediction_response(
            predicted_class=str(model_predict[0]),
            dataframe=dataframe,
            prediction_source='single',
            pipeline_version=pipeline_version,
        )

        return JSONResponse(content=response)
    except Exception as e:
        raise HTTPException(detail=str(e), status_code=400)


@app.post('/predict_batch')
async def predict_batch(request: Request):
    """
    Endpoint to make batch predictions based on the provided data.

    Args:
        request (Request): FastAPI request object containing the payload.

    Returns:
        dict: A dictionary containing the status, predicted classes, interpretation summary,
            input feature summary, pipeline version, and prediction source.
            Example:
            {
                "status": "success",
                "predicted_classes": [1, -1, 1],
                "interpretation": "共 3 条记录，其中 1 条异常，2 条正常",
                "input_summary": {
                    "feature_count": 3,
                    "feature_names": ["vibration_x", "vibration_y", "vibration_z"],
                    "sample_values": {"vibration_x": [0.1, 0.2, ...], ...}
                },
                "pipeline_version": "1.0.0",
                "prediction_source": "batch",
                "total_count": 3,
                "abnormal_count": 1,
                "normal_count": 2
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
            CONFIG_PATH
        )
        if pipeline_transform is None:
            raise ValueError('Pipeline creation failed!')

        _, dataframe_output = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )

        predicted_classes = dataframe_output['svm_predict'].tolist()
        pipeline_version = PipelineCreator.get_pipeline_version(CONFIG_PATH)
        response = build_batch_prediction_response(
            predicted_classes=predicted_classes,
            dataframe=dataframe,
            prediction_source='batch',
            pipeline_version=pipeline_version,
        )

        return JSONResponse(content=response)
    except Exception as e:
        raise HTTPException(detail=str(e), status_code=400)


@app.post('/predict_path')
async def predict_path():
    """
    Endpoint to make predictions using the data from the predefined data path.

    Returns:
        dict: A dictionary containing the status, predicted classes, interpretation summary,
            input feature summary, pipeline version, and prediction source.
            Example:
            {
                "status": "success",
                "predicted_classes": [1, -1, 1],
                "interpretation": "共 N 条记录，其中 X 条异常，Y 条正常",
                "input_summary": {
                    "feature_count": 3,
                    "feature_names": ["vibration_x", "vibration_y", "vibration_z"],
                    "sample_values": {"vibration_x": [...], ...}
                },
                "pipeline_version": "1.0.0",
                "prediction_source": "path",
                "total_count": N,
                "abnormal_count": X,
                "normal_count": Y
            }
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

        predicted_classes = dataframe_output['svm_predict'].tolist()
        pipeline_version = PipelineCreator.get_pipeline_version(CONFIG_PATH)
        response = build_batch_prediction_response(
            predicted_classes=predicted_classes,
            dataframe=dataframe,
            prediction_source='path',
            pipeline_version=pipeline_version,
        )

        return JSONResponse(content=response)
    except Exception as e:
        DataFrameChecker._log_failure(e)
        raise HTTPException(detail=str(e), status_code=400)


if __name__ == '__main__':

    uvicorn.run(app, host='0.0.0.0', port=8000)
