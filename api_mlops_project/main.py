import os
import tempfile
from typing import List, Optional, Tuple

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.feature_engineering_predict import FeatureEngPredict
from api_mlops_project.model_registry import (
    InvalidConfigError,
    ModelNotFoundError,
    ModelRegistry,
    PredictionError,
)
from api_mlops_project.request_parsers import (
    parse_predict_batch_request,
    parse_predict_path_request,
    parse_predict_request,
)
from api_mlops_project.shape import ModelInfo

app = FastAPI(
    title="Model API MLOps Project",
    description="API for machine learning model predictions with multi-model support",
    version="2.0.0",
)

DATA_PATH = 'data/dataset.parquet'

model_registry = ModelRegistry()


def _handle_prediction_error(e: Exception):
    if isinstance(e, ModelNotFoundError):
        raise HTTPException(status_code=404, detail=str(e))
    if isinstance(e, PredictionError):
        raise HTTPException(status_code=400, detail=str(e))
    if isinstance(e, ValueError):
        raise HTTPException(status_code=400, detail=str(e))
    raise HTTPException(status_code=500, detail=str(e))


def _predict_dataframe(
    dataframe: pd.DataFrame,
    model_name: Optional[str] = None,
) -> Tuple:
    try:
        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()
    except ValueError as e:
        raise PredictionError(f"Data validation failed: {str(e)}") from e
    except Exception as e:
        raise PredictionError(f"Data processing failed: {str(e)}") from e

    pipeline = model_registry.get_pipeline(model_name)

    try:
        model_predict, dataframe_output = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline
        )
        return model_predict, dataframe_output
    except Exception as e:
        raise PredictionError(f"Prediction failed: {str(e)}") from e


def _predict_single(
    data: dict,
    model_name: Optional[str] = None,
) -> Tuple[int, str]:
    dataframe = pd.DataFrame([data])
    model_predict, _ = _predict_dataframe(dataframe, model_name)
    return model_predict[0], model_name or model_registry.get_default_model_name()


def _predict_batch(
    data_list: List[dict],
    model_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    dataframe = pd.DataFrame(data_list)
    _, dataframe_output = _predict_dataframe(dataframe, model_name)
    return dataframe_output, model_name or model_registry.get_default_model_name()


def _predict_from_path(
    data_path: str,
    model_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    dataframe = DataLoader.read_data_dataframe(data_path)
    if dataframe is None or dataframe.empty:
        raise ValueError('DataFrame is empty or None!')
    _, dataframe_output = _predict_dataframe(dataframe, model_name)
    return dataframe_output, model_name or model_registry.get_default_model_name()


@app.get('/data')
def get_data():
    try:
        dataframe = DataLoader.read_data_dataframe(DATA_PATH)
        if dataframe is None or dataframe.empty:
            raise ValueError('DataFrame is empty or None!')
        return JSONResponse(content=dataframe.to_dict())
    except ValueError as e:
        raise HTTPException(detail=str(e), status_code=400)
    except Exception as e:
        raise HTTPException(detail=str(e), status_code=500)


@app.get('/models')
def list_models():
    try:
        models = model_registry.list_models()
        return JSONResponse(
            content={
                'status': 'success',
                'default_model': model_registry.get_default_model_name(),
                'models': models,
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/models/register')
def register_model(model_info: ModelInfo):
    try:
        model_registry.register_model(
            model_name=model_info.model_name,
            config_path=model_info.config_path,
            description=model_info.description,
        )
        return JSONResponse(
            content={
                'status': 'success',
                'message': f"Model '{model_info.model_name}' registered successfully",
                'model': {
                    'model_name': model_info.model_name,
                    'config_path': model_info.config_path,
                    'description': model_info.description,
                },
            }
        )
    except InvalidConfigError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete('/models/{model_name}')
def unregister_model(model_name: str):
    try:
        model_registry.unregister_model(model_name)
        return JSONResponse(
            content={
                'status': 'success',
                'message': f"Model '{model_name}' unregistered successfully",
            }
        )
    except ModelNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/models/{model_name}/set_default')
def set_default_model(model_name: str):
    try:
        model_registry.set_default_model(model_name)
        return JSONResponse(
            content={
                'status': 'success',
                'message': f"Model '{model_name}' set as default",
                'default_model': model_name,
            }
        )
    except ModelNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/process_data')
async def process_data(
    file: UploadFile = File(...),
    model_name: Optional[str] = None,
):
    temp_filename = None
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

        model_predict, _ = _predict_dataframe(dataframe, model_name)

        return {
            'status': 'success',
            'model_name': model_name or model_registry.get_default_model_name(),
            'predictions': model_predict.tolist(),
        }
    except Exception as e:
        _handle_prediction_error(e)
    finally:
        if temp_filename and os.path.exists(temp_filename):
            os.remove(temp_filename)


@app.post('/predict')
async def predict(request: Request):
    """
    Endpoint to make predictions with optional model selection.

    Supports two request formats:
    - Old format (flat JSON): {"vibration_x": 1.0, "vibration_y": 2.0, "vibration_z": 3.0}
    - New format: {"data": {"vibration_x": 1.0, ...}, "model_name": "optional_model"}
    """
    try:
        json_data = await request.json()
        data, model_name = parse_predict_request(json_data)
        prediction, used_model = _predict_single(data, model_name)

        return JSONResponse(
            {
                'status': 'success',
                'model_name': used_model,
                'predicted_class': f'{prediction}',
            }
        )
    except Exception as e:
        _handle_prediction_error(e)


@app.post('/predict_batch')
async def predict_batch(request: Request):
    """
    Endpoint to make batch predictions with optional model selection.

    Supports two request formats:
    - Old format (list): [{"vibration_x": 1.0, ...}, {...}]
    - New format: {"data": [{...}, {...}], "model_name": "optional_model"}
    """
    try:
        json_data = await request.json()
        data_list, model_name = parse_predict_batch_request(json_data)
        dataframe_output, used_model = _predict_batch(data_list, model_name)

        return JSONResponse(
            {
                'status': 'success',
                'model_name': used_model,
                'predicted_class': dataframe_output['svm_predict'].to_json(
                    orient='records'
                ),
            }
        )
    except Exception as e:
        _handle_prediction_error(e)


@app.post('/predict_path')
async def predict_path(request: Request):
    """
    Endpoint to make predictions using the default dataset with optional model selection.

    Supports:
    - No request body (uses default model)
    - Request body: {"model_name": "optional_model"}
    """
    try:
        model_name = None
        try:
            json_data = await request.json()
            model_name = parse_predict_path_request(json_data)
        except Exception:
            pass

        dataframe_output, used_model = _predict_from_path(DATA_PATH, model_name)

        return JSONResponse(
            {
                'status': 'success',
                'model_name': used_model,
                'predicted_class': dataframe_output['svm_predict'].to_json(
                    orient='records'
                ),
            }
        )
    except Exception as e:
        _handle_prediction_error(e)


if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
