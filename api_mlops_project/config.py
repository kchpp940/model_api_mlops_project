import os
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class AppConfig:
    data_path: str = 'data/dataset.parquet'
    config_path: str = 'artifacts/pipeline.jsonc'
    model_path: Optional[str] = None
    log_dir: str = 'logs'
    upload_dir: str = 'uploads'
    host: str = '0.0.0.0'
    port: int = 8000

    def __post_init__(self):
        self.data_path = os.environ.get('DATA_PATH', self.data_path)
        self.config_path = os.environ.get('PIPELINE_CONFIG_PATH', self.config_path)
        self.log_dir = os.environ.get('LOG_DIR', self.log_dir)
        self.upload_dir = os.environ.get('UPLOAD_DIR', self.upload_dir)
        self.host = os.environ.get('HOST', self.host)
        port_env = os.environ.get('PORT')
        if port_env:
            self.port = int(port_env)

    def to_dict(self) -> Dict:
        return {
            'data_path': self.data_path,
            'config_path': self.config_path,
            'model_path': self.model_path,
            'log_dir': self.log_dir,
            'upload_dir': self.upload_dir,
            'host': self.host,
            'port': self.port,
        }


@dataclass
class AppState:
    config: AppConfig = field(default_factory=AppConfig)
    startup_checks_passed: bool = False
    startup_errors: Dict[str, str] = field(default_factory=dict)
    startup_check_details: list = field(default_factory=list)
    initialized: bool = False

    def set_startup_result(self, passed: bool, checks: list, errors: Dict[str, str]):
        self.startup_checks_passed = passed
        self.startup_check_details = checks
        self.startup_errors = errors
        self.initialized = True

    def health_status(self) -> Dict:
        if not self.initialized:
            return {
                'status': 'unhealthy',
                'overall_passed': False,
                'message': 'Startup checks not completed yet',
                'checks': [],
                'errors': {},
            }

        return {
            'status': 'healthy' if self.startup_checks_passed else 'unhealthy',
            'overall_passed': self.startup_checks_passed,
            'message': 'All checks passed' if self.startup_checks_passed else self._format_errors(),
            'checks': self.startup_check_details,
            'errors': self.startup_errors,
            'config': self.config.to_dict(),
        }

    def _format_errors(self) -> str:
        if not self.startup_errors:
            return 'Unknown startup failure'
        return '; '.join(f'{k}: {v}' for k, v in self.startup_errors.items())


app_state = AppState()


def get_config() -> AppConfig:
    return app_state.config


def get_state() -> AppState:
    return app_state
