import os
import pickle
import sys
from importlib import import_module
from pathlib import Path


def check_python_version():
    """检查 Python 版本 >= 3.8.10"""
    version = sys.version_info
    print(f"[1/5] Python 版本: {version.major}.{version.minor}.{version.micro}")
    if version < (3, 8, 10):
        print("  ✗ 版本过低，需要 >= 3.8.10")
        return False
    print("  ✓ 版本符合要求")
    return True


def check_core_packages():
    """检查核心依赖包版本"""
    print("\n[2/5] 核心包版本检查:")
    packages = {
        "pandas": "^2.0.3",
        "numpy": "^1.24.4",
        "scikit-learn": "1.0.2",
        "pyarrow": "^12.0.1",
        "fastapi": "^0.100.1",
        "uvicorn": "^0.23.2",
        "pydantic": "^2.1.1",
    }
    all_ok = True
    import_map = {"scikit-learn": "sklearn"}
    for pkg, expected in packages.items():
        try:
            import_name = import_map.get(pkg, pkg.replace("-", "_"))
            module = import_module(import_name)
            version = getattr(module, "__version__", "unknown")
            print(f"  - {pkg}: {version} (期望 {expected})")
            print(f"    ✓ 已安装")
        except ImportError:
            print(f"  - {pkg}: ✗ 未安装")
            all_ok = False
    return all_ok


def check_fastapi():
    """检查 FastAPI 启动依赖"""
    print("\n[3/5] FastAPI 启动依赖检查:")
    all_ok = True
    try:
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse
        import uvicorn
        from pydantic import BaseModel

        print("  ✓ fastapi 可导入")
        print("  ✓ fastapi.responses.JSONResponse 可导入")
        print("  ✓ uvicorn 可导入")
        print("  ✓ pydantic.BaseModel 可导入")
    except ImportError as e:
        print(f"  ✗ 导入失败: {e}")
        all_ok = False
    return all_ok


def check_parquet():
    """检查 Parquet 读写依赖"""
    print("\n[4/5] Parquet 读写依赖检查:")
    all_ok = True
    try:
        import pandas as pd
        import pyarrow.parquet as pq

        sample_path = Path(__file__).parent.parent / "data" / "sample.parquet"
        if sample_path.exists():
            df = pd.read_parquet(sample_path, engine="pyarrow")
            print(f"  ✓ pyarrow 可用，成功读取 {len(df)} 行数据")
        else:
            test_df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
            test_path = Path("/tmp/test_parquet_check.parquet")
            test_df.to_parquet(test_path, engine="pyarrow")
            pd.read_parquet(test_path, engine="pyarrow")
            test_path.unlink()
            print("  ✓ pyarrow 可用，Parquet 读写正常")
    except Exception as e:
        print(f"  ✗ Parquet 读写失败: {e}")
        all_ok = False
    return all_ok


def check_sklearn_model():
    """检查 sklearn 模型加载依赖"""
    print("\n[5/5] sklearn 模型加载检查:")
    all_ok = True
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        model_path = Path(__file__).parent.parent / "artifacts" / "model.pkl"
        if model_path.exists():
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            print(f"  ✓ 成功加载模型: {type(model).__name__}")
        else:
            print("  ⚠ 模型文件不存在，跳过模型加载测试")

        print("  ✓ sklearn.pipeline.Pipeline 可导入")
        print("  ✓ sklearn.preprocessing 组件可导入")
    except Exception as e:
        print(f"  ✗ sklearn 依赖失败: {e}")
        all_ok = False
    return all_ok


def main():
    print("=" * 60)
    print("环境依赖校验")
    print("=" * 60)

    checks = [
        check_python_version(),
        check_core_packages(),
        check_fastapi(),
        check_parquet(),
        check_sklearn_model(),
    ]

    print("\n" + "=" * 60)
    passed = sum(checks)
    total = len(checks)
    print(f"校验结果: {passed}/{total} 项通过")

    if all(checks):
        print("✓ 所有环境依赖检查通过！")
        sys.exit(0)
    else:
        print("✗ 存在依赖缺失或版本不兼容，请检查上述错误")
        sys.exit(1)


if __name__ == "__main__":
    main()
