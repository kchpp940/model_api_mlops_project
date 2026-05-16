FROM python:3.8-slim-buster

WORKDIR /home/project/

COPY . .

ENV API_MLOPS_DATA_DIR=/home/project/data
ENV API_MLOPS_ARTIFACTS_DIR=/home/project/artifacts
ENV API_MLOPS_LOG_DIR=/home/project/logs
ENV API_MLOPS_CONFIG_FILE=/home/project/artifacts/pipeline.jsonc
ENV API_MLOPS_DATASET_FILE=/home/project/data/dataset.parquet
ENV API_MLOPS_UPLOAD_TEMP_DIR=/home/project/tmp/uploads
ENV API_MLOPS_PREDICTION_OUTPUT_DIR=/home/project/outputs/predictions

RUN apt-get clean && apt-get update &&  apt-get install -y curl \ 
    && pip install --no-cache-dir --upgrade pip \
    && pip install poetry \
    && poetry config virtualenvs.create false \
    && poetry install --no-root 

EXPOSE 8000

CMD ["poetry", "run", "uvicorn", "api_mlops_project.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]