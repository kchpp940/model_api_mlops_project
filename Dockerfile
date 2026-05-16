FROM python:3.8-slim-buster

WORKDIR /home/project/

COPY pyproject.toml poetry.lock* ./
COPY api_mlops_project ./api_mlops_project
COPY artifacts ./artifacts
COPY data ./data

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --upgrade pip \
    && pip install poetry \
    && poetry config virtualenvs.create false \
    && poetry install --no-root --without dev --without doc \
    && rm -rf /root/.cache

EXPOSE 8000

CMD ["uvicorn", "api_mlops_project.main:app", "--host", "0.0.0.0", "--port", "8000"]