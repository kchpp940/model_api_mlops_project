import os
from pathlib import Path


class ConfigError(Exception):
    pass


def _resolve_path(env_var: str, default: str) -> Path:
    value = os.getenv(env_var, default)
    return Path(value).resolve()


def resolve_artifact_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


PROJECT_ROOT = Path(__file__).parent.parent.resolve()

DATA_DIR = _resolve_path(
    "API_MLOPS_DATA_DIR",
    str(PROJECT_ROOT / "data"),
)
ARTIFACTS_DIR = _resolve_path(
    "API_MLOPS_ARTIFACTS_DIR",
    str(PROJECT_ROOT / "artifacts"),
)
LOG_DIR = _resolve_path(
    "API_MLOPS_LOG_DIR",
    str(PROJECT_ROOT / "logs"),
)
UPLOAD_TEMP_DIR = _resolve_path(
    "API_MLOPS_UPLOAD_TEMP_DIR",
    str(PROJECT_ROOT / "tmp" / "uploads"),
)
PREDICTION_OUTPUT_DIR = _resolve_path(
    "API_MLOPS_PREDICTION_OUTPUT_DIR",
    str(PROJECT_ROOT / "outputs" / "predictions"),
)

CONFIG_FILE = _resolve_path(
    "API_MLOPS_CONFIG_FILE",
    str(ARTIFACTS_DIR / "pipeline.jsonc"),
)

DATASET_FILE = _resolve_path(
    "API_MLOPS_DATASET_FILE",
    str(DATA_DIR / "dataset.parquet"),
)

FAILURE_LOG_FILE = LOG_DIR / "failure.log"

for _dir in [LOG_DIR, UPLOAD_TEMP_DIR, PREDICTION_OUTPUT_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


def validate_config() -> None:
    errors = []
    if not CONFIG_FILE.exists():
        errors.append(f"配置文件不存在: {CONFIG_FILE}")
    if not DATA_DIR.exists():
        errors.append(f"数据目录不存在: {DATA_DIR}")
    if not ARTIFACTS_DIR.exists():
        errors.append(f"模型目录不存在: {ARTIFACTS_DIR}")
    if errors:
        raise ConfigError(
            "配置验证失败:\n"
            + "\n".join(f"  - {e}" for e in errors)
            + "\n\n请通过以下环境变量配置正确路径:\n"
            + "  API_MLOPS_DATA_DIR: 数据文件目录\n"
            + "  API_MLOPS_ARTIFACTS_DIR: 模型/artifacts 目录\n"
            + "  API_MLOPS_LOG_DIR: 日志目录\n"
            + "  API_MLOPS_CONFIG_FILE: pipeline 配置文件路径\n"
            + "  API_MLOPS_DATASET_FILE: 数据集文件路径\n"
            + "  API_MLOPS_UPLOAD_TEMP_DIR: 上传临时目录\n"
            + "  API_MLOPS_PREDICTION_OUTPUT_DIR: 预测输出目录"
        )
