from pathlib import Path
from contextlib import contextmanager
from datetime import datetime
from typing import Generator
import uuid


BASE_DIR = Path(__file__).resolve().parent.parent

RUNTIME_DIR = BASE_DIR / 'runtime'
UPLOADS_DIR = RUNTIME_DIR / 'uploads'
OUTPUTS_DIR = RUNTIME_DIR / 'outputs'
LOGS_DIR = RUNTIME_DIR / 'logs'
CACHE_DIR = RUNTIME_DIR / 'cache'

ARTIFACTS_DIR = BASE_DIR / 'artifacts'
DATA_DIR = BASE_DIR / 'data'

CONFIG_PATH = ARTIFACTS_DIR / 'pipeline.jsonc'
MODEL_PATH = ARTIFACTS_DIR / 'model.pkl'
DATA_PATH = DATA_DIR / 'dataset.parquet'
FAILURE_LOG_PATH = LOGS_DIR / 'failure.log'


def ensure_directories() -> None:
    for directory in [RUNTIME_DIR, UPLOADS_DIR, OUTPUTS_DIR, LOGS_DIR, CACHE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def safe_join_outputs(filename: str) -> Path:
    target = (OUTPUTS_DIR / filename).resolve()
    try:
        target.relative_to(OUTPUTS_DIR.resolve())
    except ValueError:
        raise ValueError(f"Invalid path: {filename}")
    return target


def generate_output_filename(prefix: str = 'predictions', suffix: str = '.parquet') -> str:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f'{prefix}_{timestamp}{suffix}'


@contextmanager
def temp_upload_file(suffix: str = '') -> Generator[Path, None, None]:
    temp_path = UPLOADS_DIR / f'temp_{uuid.uuid4().hex}{suffix}'
    try:
        yield temp_path
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


@contextmanager
def output_file(filename: str) -> Generator[Path, None, None]:
    file_path = safe_join_outputs(filename)
    try:
        yield file_path
    except Exception:
        if file_path.exists():
            try:
                file_path.unlink()
            except OSError:
                pass
        raise
