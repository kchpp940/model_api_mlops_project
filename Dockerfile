FROM python:3.8-slim-buster

WORKDIR /home/project/

ENV DATA_PATH=data/dataset.parquet
ENV PIPELINE_CONFIG_PATH=artifacts/pipeline.jsonc
ENV LOG_DIR=logs
ENV UPLOAD_DIR=uploads
ENV HOST=0.0.0.0
ENV PORT=8000

COPY . .

RUN apt-get clean && apt-get update &&  apt-get install -y curl \ 
    && pip install --no-cache-dir --upgrade pip \
    && pip install poetry \
    && poetry config virtualenvs.create false \
    && poetry install --no-root \
    && mkdir -p ${LOG_DIR} ${UPLOAD_DIR} \
    && chmod +x start.sh

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

EXPOSE ${PORT}

CMD ["./start.sh"]