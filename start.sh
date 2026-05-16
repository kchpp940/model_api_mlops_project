#!/bin/bash

export DATA_PATH=${DATA_PATH:-data/dataset.parquet}
export PIPELINE_CONFIG_PATH=${PIPELINE_CONFIG_PATH:-artifacts/pipeline.jsonc}
export LOG_DIR=${LOG_DIR:-logs}
export UPLOAD_DIR=${UPLOAD_DIR:-uploads}
export HOST=${HOST:-0.0.0.0}
export PORT=${PORT:-8000}

echo "=========================================="
echo "Starting MLOps API Server"
echo "=========================================="
echo "Configuration:"
echo "  DATA_PATH: $DATA_PATH"
echo "  PIPELINE_CONFIG_PATH: $PIPELINE_CONFIG_PATH"
echo "  LOG_DIR: $LOG_DIR"
echo "  UPLOAD_DIR: $UPLOAD_DIR"
echo "  HOST: $HOST"
echo "  PORT: $PORT"
echo "=========================================="
echo "Startup checks will run during app initialization."
echo "Check /health endpoint for status after startup."
echo "=========================================="

exec uvicorn api_mlops_project.main:app --host "$HOST" --port "$PORT"
