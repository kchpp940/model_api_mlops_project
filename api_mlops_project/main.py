import json
import os
import tempfile
from typing import Dict

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.prediction_service import PredictionResult, PredictionService

app = FastAPI()

CONFIG_PATH = 'artifacts/pipeline.jsonc'
DATA_PATH = 'data/dataset.parquet'

prediction_service = PredictionService(CONFIG_PATH, DATA_PATH)


def _to_predict_response(result: PredictionResult) -> Dict:
    return {
        'status': 'success',
        'predicted_class': f'{result.predictions[0]}',
    }


def _to_predict_batch_response(result: PredictionResult) -> Dict:
    return {
        'status': 'success',
        'predicted_class': json.dumps(result.predictions),
    }


def _to_process_data_response(result: PredictionResult) -> Dict:
    return {
        'predictions': result.predictions,
    }


@app.get('/data')
def get_data():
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
    try:
        _, file_extension = os.path.splitext(file.filename)
        with tempfile.NamedTemporaryFile(
            suffix=file_extension, delete=False
        ) as temp:
            temp.write(file.file.read())
            temp_filename = temp.name

        result = prediction_service.predict_from_file(temp_filename)

        os.remove(temp_filename)

        return _to_process_data_response(result)
    except Exception as e:
        return HTTPException(detail=str(e), status_code=400)


@app.post('/predict')
async def predict(request: Request):
    try:
        json_data = await request.json()
        result = prediction_service.predict_single(json_data)
        return JSONResponse(_to_predict_response(result))
    except Exception as e:
        return HTTPException(detail=str(e), status_code=400)


@app.post('/predict_batch')
async def predict_batch(request: Request):
    try:
        json_data = await request.json()
        result = prediction_service.predict_batch(json_data)
        return JSONResponse(_to_predict_batch_response(result))
    except Exception as e:
        raise HTTPException(detail=str(e), status_code=400)


@app.post('/predict_path')
async def predict_path():
    try:
        result = prediction_service.predict_from_path()
        return JSONResponse(_to_predict_batch_response(result))
    except Exception as e:
        DataFrameChecker._log_failure(e)
        raise HTTPException(detail=str(e), status_code=400)


if __name__ == '__main__':

    uvicorn.run(app, host='0.0.0.0', port=8000)
