import argparse
import json
import os
import pickle
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, List, Optional


@dataclass
class CheckResult:
    name: str
    passed: bool
    error: Optional[str] = None
    details: List[str] = field(default_factory=list)


class CheckRunner:
    def __init__(self):
        self.results: List[CheckResult] = []
        self.project_root = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )

    def run(self, check_name: str, check_func: Callable[[], CheckResult]) -> CheckResult:
        print(f"[{check_name}] Running...", flush=True)
        try:
            result = check_func()
        except Exception as e:
            result = CheckResult(
                name=check_name,
                passed=False,
                error=f"Unexpected error: {str(e)}",
            )
        self.results.append(result)
        status = "PASS" if result.passed else "FAIL"
        print(f"[{check_name}] {status}", flush=True)
        if not result.passed:
            if result.error:
                print(f"  Error: {result.error}", flush=True)
            for detail in result.details:
                print(f"  - {detail}", flush=True)
        print(flush=True)
        return result

    def print_summary(self) -> int:
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        failed = total - passed

        print("=" * 60, flush=True)
        print("QUALITY CHECK SUMMARY", flush=True)
        print("=" * 60, flush=True)
        print(f"Total checks: {total}", flush=True)
        print(f"Passed:       {passed}", flush=True)
        print(f"Failed:       {failed}", flush=True)
        print(flush=True)

        if failed > 0:
            print("Failed checks:", flush=True)
            for r in self.results:
                if not r.passed:
                    print(f"  - {r.name}", flush=True)
                    if r.error:
                        print(f"    {r.error}", flush=True)
            print(flush=True)
            return 1
        else:
            print("All checks passed!", flush=True)
            return 0


def _parse_blue_output(stdout: str) -> Optional[str]:
    for line in stdout.strip().split("\n"):
        line = line.strip()
        if line and not line.startswith("---") and not line.startswith("+++") and not line.startswith("@@"):
            if line.endswith(".py") or ".py " in line:
                return line
    return None


def _parse_isort_output(stdout: str) -> Optional[str]:
    for line in stdout.strip().split("\n"):
        line = line.strip()
        if line and "Imports are incorrectly sorted" not in line:
            if line.endswith(".py") or ".py " in line:
                return line
    return None


def _parse_pytest_output(stdout: str) -> Optional[str]:
    for line in stdout.strip().split("\n"):
        line = line.strip()
        if "FAILED" in line or "ERROR" in line:
            test_name = line.split()[0] if line.split() else line
            return test_name
    return None


def check_config() -> CheckResult:
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "artifacts",
        "pipeline.jsonc",
    )
    if not os.path.exists(config_path):
        return CheckResult(
            name="config",
            passed=False,
            error=f"Config file not found: {config_path}",
        )
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
    except json.JSONDecodeError as e:
        return CheckResult(
            name="config",
            passed=False,
            error=f"Invalid JSON in config: {str(e)}",
        )

    if "steps" not in config:
        return CheckResult(
            name="config",
            passed=False,
            error="Missing 'steps' key in config",
        )

    valid_steps = {
        "expand_features",
        "qtransf",
        "poly_feature",
        "stdscaler",
        "model",
    }
    invalid_steps = []
    for step_name in config["steps"]:
        if step_name not in valid_steps:
            invalid_steps.append(step_name)

    if invalid_steps:
        return CheckResult(
            name="config",
            passed=False,
            error=f"Invalid step names: {', '.join(invalid_steps)}",
        )

    model_path = config["steps"].get("model")
    if not model_path:
        return CheckResult(
            name="config",
            passed=False,
            error="Missing 'model' step in config",
        )

    return CheckResult(name="config", passed=True)


def check_artifact() -> CheckResult:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_root, "artifacts", "model.pkl")

    if not os.path.exists(model_path):
        return CheckResult(
            name="artifact",
            passed=False,
            error=f"Model artifact not found: {model_path}",
        )

    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        return CheckResult(
            name="artifact",
            passed=False,
            error=f"Failed to load model: {str(e)}",
        )

    if not hasattr(model, "predict"):
        return CheckResult(
            name="artifact",
            passed=False,
            error="Loaded object does not have a 'predict' method",
        )

    return CheckResult(name="artifact", passed=True)


def _check_module_available(module_name: str, display_name: str) -> Optional[CheckResult]:
    try:
        __import__(module_name)
        return None
    except ImportError:
        return CheckResult(
            name=display_name,
            passed=False,
            error=f"缺少开发依赖 {module_name}。请安装 dev 依赖组：`poetry install --with dev`",
        )


def check_format() -> CheckResult:
    missing = _check_module_available("blue", "format")
    if missing:
        return missing

    cmd = [sys.executable, "-m", "blue", "--check", "."]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    if result.returncode == 0:
        return CheckResult(name="format", passed=True)

    first_file = _parse_blue_output(result.stdout) or _parse_blue_output(result.stderr)
    details = [
        f"Command: {' '.join(cmd)}",
    ]
    if first_file:
        details.append(f"First file: {first_file}")

    return CheckResult(
        name="format",
        passed=False,
        error="Code formatting issues detected. Run `blue .` to fix.",
        details=details,
    )


def check_imports() -> CheckResult:
    missing = _check_module_available("isort", "imports")
    if missing:
        return missing

    cmd = [sys.executable, "-m", "isort", "--check", "."]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    if result.returncode == 0:
        return CheckResult(name="imports", passed=True)

    first_file = _parse_isort_output(result.stdout) or _parse_isort_output(result.stderr)
    details = [
        f"Command: {' '.join(cmd)}",
    ]
    if first_file:
        details.append(f"First file: {first_file}")

    return CheckResult(
        name="imports",
        passed=False,
        error="Import sorting issues detected. Run `isort .` to fix.",
        details=details,
    )


def check_tests() -> CheckResult:
    missing = _check_module_available("pytest", "tests")
    if missing:
        return missing

    cmd = [sys.executable, "-m", "pytest", "-v", "--no-header"]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    if result.returncode == 0:
        return CheckResult(name="tests", passed=True)

    first_failure = _parse_pytest_output(result.stdout)
    details = [
        f"Command: {' '.join(cmd)}",
    ]
    if first_failure:
        details.append(f"First failure: {first_failure}")

    return CheckResult(
        name="tests",
        passed=False,
        error="Some tests failed. Run `pytest -v` for details.",
        details=details,
    )


def check_api_smoke() -> CheckResult:
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return CheckResult(
            name="api_smoke",
            passed=False,
            error="缺少开发依赖 fastapi[all]。TestClient 需要 httpx。请安装 dev 依赖组：`poetry install --with dev`",
        )

    try:
        from api_mlops_project.main import app
    except Exception as e:
        return CheckResult(
            name="api_smoke",
            passed=False,
            error=f"Failed to import FastAPI app: {str(e)}",
        )

    try:
        with TestClient(app) as client:
            test_payload = {
                "vibration_x": 1.0,
                "vibration_y": 1.5,
                "vibration_z": 0.5,
            }
            response = client.post("/predict", json=test_payload)
            if response.status_code != 200:
                return CheckResult(
                    name="api_smoke",
                    passed=False,
                    error=f"POST /predict (success case) returned status {response.status_code}: {response.text}",
                )
            result = response.json()
            if "status" not in result or result["status"] != "success":
                return CheckResult(
                    name="api_smoke",
                    passed=False,
                    error=f"POST /predict (success case) returned unexpected result: {result}",
                )

            bad_payload = {"bad_field": "value"}
            response = client.post("/predict", json=bad_payload)
            if response.status_code != 400:
                return CheckResult(
                    name="api_smoke",
                    passed=False,
                    error=f"POST /predict (failure case) expected HTTP status 400, got {response.status_code}: {response.text}",
                )
            result = response.json()
            if not isinstance(result, dict) or "detail" not in result:
                return CheckResult(
                    name="api_smoke",
                    passed=False,
                    error=f"POST /predict (failure case) response missing 'detail' field: {result}",
                )
    except Exception as e:
        return CheckResult(
            name="api_smoke",
            passed=False,
            error=f"API smoke test failed: {str(e)}",
        )

    return CheckResult(name="api_smoke", passed=True)


CHECKS = {
    "format": check_format,
    "imports": check_imports,
    "tests": check_tests,
    "config": check_config,
    "artifact": check_artifact,
    "api_smoke": check_api_smoke,
}


def main():
    parser = argparse.ArgumentParser(
        description="Run project quality checks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available checks:
  format      - Check code formatting with blue
  imports     - Check import sorting with isort
  tests       - Run pytest test suite
  config      - Validate pipeline.jsonc configuration
  artifact    - Validate model.pkl artifact
  api_smoke   - Smoke test FastAPI endpoints with TestClient

Examples:
  python -m api_mlops_project.checks              # Run all checks
  python -m api_mlops_project.checks format       # Run only format check
  python -m api_mlops_project.checks tests config # Run specific checks
        """,
    )
    parser.add_argument(
        "checks",
        nargs="*",
        help="Names of checks to run (default: all)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available checks",
    )

    args = parser.parse_args()

    if args.list:
        print("Available checks:")
        for name in CHECKS:
            print(f"  {name}")
        return 0

    runner = CheckRunner()

    if args.checks:
        for name in args.checks:
            if name not in CHECKS:
                print(f"Error: Unknown check '{name}'", file=sys.stderr)
                print(f"Available checks: {', '.join(CHECKS.keys())}", file=sys.stderr)
                return 2
            runner.run(name, CHECKS[name])
    else:
        for name, func in CHECKS.items():
            runner.run(name, func)

    return runner.print_summary()


if __name__ == "__main__":
    sys.exit(main())
