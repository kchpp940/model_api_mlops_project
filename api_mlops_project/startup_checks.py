import json
import logging
import os
import pickle
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from api_mlops_project.config import AppConfig, get_config, get_state

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    message: str
    details: Optional[str] = None


@dataclass
class StartupCheckReport:
    overall_passed: bool = False
    checks: List[CheckResult] = field(default_factory=list)
    model_path: Optional[str] = None
    config_used: Optional[AppConfig] = None

    def add_check(self, check: CheckResult) -> None:
        self.checks.append(check)
        logger.info(
            f"[{'PASS' if check.passed else 'FAIL'}] {check.name}: {check.message}"
        )
        if check.details:
            logger.debug(f"  Details: {check.details}")

    def compute_overall(self) -> bool:
        self.overall_passed = all(check.passed for check in self.checks)
        return self.overall_passed

    def to_dict(self) -> Dict:
        return {
            'overall_passed': self.overall_passed,
            'checks': [
                {
                    'name': c.name,
                    'passed': c.passed,
                    'message': c.message,
                    'details': c.details,
                }
                for c in self.checks
            ],
            'model_path': self.model_path,
        }

    def get_failed_checks(self) -> List[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def get_errors_dict(self) -> Dict[str, str]:
        return {c.name: c.message for c in self.get_failed_checks()}

    def get_failure_summary(self) -> str:
        failed = self.get_failed_checks()
        if not failed:
            return 'All checks passed'
        return '; '.join(f'{c.name}: {c.message}' for c in failed)


class StartupChecker:
    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or get_config()
        self.report = StartupCheckReport()
        self.report.config_used = self.config

    def _check_file_readable(self, path: str, name: str) -> CheckResult:
        if not os.path.exists(path):
            return CheckResult(
                name=name,
                passed=False,
                message=f'File not found: {path}',
                details=f'Expected path does not exist: {os.path.abspath(path)}',
            )
        if not os.path.isfile(path):
            return CheckResult(
                name=name,
                passed=False,
                message=f'Path is not a file: {path}',
                details=f'Expected a file but found: {os.path.abspath(path)}',
            )
        if not os.access(path, os.R_OK):
            return CheckResult(
                name=name,
                passed=False,
                message=f'File not readable: {path}',
                details=f'Permission denied when reading: {os.path.abspath(path)}',
            )
        return CheckResult(
            name=name,
            passed=True,
            message=f'File is readable: {path}',
            details=f'Absolute path: {os.path.abspath(path)}',
        )

    def _check_directory(self, path: str, name: str) -> CheckResult:
        if not os.path.exists(path):
            try:
                os.makedirs(path, exist_ok=True)
                return CheckResult(
                    name=name,
                    passed=True,
                    message=f'Created directory: {path}',
                    details=f'Absolute path: {os.path.abspath(path)}',
                )
            except Exception as e:
                return CheckResult(
                    name=name,
                    passed=False,
                    message=f'Failed to create directory: {path}',
                    details=f'Error: {str(e)}',
                )
        if not os.path.isdir(path):
            return CheckResult(
                name=name,
                passed=False,
                message=f'Path is not a directory: {path}',
                details=f'Expected a directory but found: {os.path.abspath(path)}',
            )
        if not os.access(path, os.W_OK):
            return CheckResult(
                name=name,
                passed=False,
                message=f'Directory not writable: {path}',
                details=f'Permission denied when writing to: {os.path.abspath(path)}',
            )
        return CheckResult(
            name=name,
            passed=True,
            message=f'Directory is accessible: {path}',
            details=f'Absolute path: {os.path.abspath(path)}',
        )

    def check_dataset_file(self) -> CheckResult:
        check = self._check_file_readable(self.config.data_path, 'dataset_file')
        self.report.add_check(check)
        return check

    def check_pipeline_config(self) -> CheckResult:
        check = self._check_file_readable(self.config.config_path, 'pipeline_config')
        if not check.passed:
            self.report.add_check(check)
            return check

        try:
            with open(self.config.config_path, 'rb') as f:
                config_data = json.load(f)

            if 'steps' not in config_data:
                check = CheckResult(
                    name='pipeline_config',
                    passed=False,
                    message='Config missing "steps" key',
                    details='The pipeline configuration must contain a "steps" object',
                )
                self.report.add_check(check)
                return check

            if 'model' not in config_data['steps']:
                check = CheckResult(
                    name='pipeline_config',
                    passed=False,
                    message='Config missing "model" step',
                    details='The pipeline steps must contain a "model" entry',
                )
                self.report.add_check(check)
                return check

            model_path = config_data['steps']['model']
            self.report.model_path = model_path
            self.config.model_path = model_path

            check = CheckResult(
                name='pipeline_config',
                passed=True,
                message='Pipeline config parsed successfully',
                details=f'Found {len(config_data["steps"])} steps, model path: {model_path}',
            )
        except json.JSONDecodeError as e:
            check = CheckResult(
                name='pipeline_config',
                passed=False,
                message='Config parsing failed',
                details=f'JSON decode error: {str(e)}',
            )
        except Exception as e:
            check = CheckResult(
                name='pipeline_config',
                passed=False,
                message='Config validation failed',
                details=f'Error: {str(e)}',
            )

        self.report.add_check(check)
        return check

    def check_model_file(self) -> CheckResult:
        if not self.report.model_path:
            check = CheckResult(
                name='model_file',
                passed=False,
                message='Model path not available',
                details='Pipeline config must be checked first to get model path',
            )
            self.report.add_check(check)
            return check

        check = self._check_file_readable(self.report.model_path, 'model_file')
        if not check.passed:
            self.report.add_check(check)
            return check

        try:
            with open(self.report.model_path, 'rb') as f:
                pickle.load(f)
            check = CheckResult(
                name='model_file',
                passed=True,
                message='Model file loaded successfully',
                details=f'Absolute path: {os.path.abspath(self.report.model_path)}',
            )
        except Exception as e:
            check = CheckResult(
                name='model_file',
                passed=False,
                message='Model file loading failed',
                details=f'Pickle load error: {str(e)}',
            )

        self.report.add_check(check)
        return check

    def check_log_directory(self) -> CheckResult:
        check = self._check_directory(self.config.log_dir, 'log_directory')
        self.report.add_check(check)
        return check

    def check_upload_directory(self) -> CheckResult:
        check = self._check_directory(self.config.upload_dir, 'upload_directory')
        self.report.add_check(check)
        return check

    def run_all_checks(self) -> StartupCheckReport:
        logger.info('=' * 60)
        logger.info('Running startup pre-flight checks...')
        logger.info('=' * 60)
        logger.info(f'Using config: {self.config.to_dict()}')

        self.check_dataset_file()
        self.check_pipeline_config()
        self.check_model_file()
        self.check_log_directory()
        self.check_upload_directory()

        self.report.compute_overall()

        logger.info('=' * 60)
        if self.report.overall_passed:
            logger.info('All startup checks PASSED.')
        else:
            logger.error(
                f'Startup checks FAILED: {self.report.get_failure_summary()}'
            )
        logger.info('=' * 60)

        return self.report


def run_startup_checks(config: Optional[AppConfig] = None) -> StartupCheckReport:
    checker = StartupChecker(config)
    report = checker.run_all_checks()

    state = get_state()
    state.set_startup_result(
        passed=report.overall_passed,
        checks=report.to_dict()['checks'],
        errors=report.get_errors_dict(),
    )

    return report


def main() -> int:
    report = run_startup_checks()
    return 0 if report.overall_passed else 1


if __name__ == '__main__':
    sys.exit(main())
