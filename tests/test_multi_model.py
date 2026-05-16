import json
import os
import pickle
import tempfile

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from api_mlops_project.pipeline_utils import PipelineCreator


class TestMultiModelSupport:
    def test_load_different_pipeline_configs(self, config_path: str):
        pipeline1 = PipelineCreator.create_pipeline_from_file(config_path)
        assert isinstance(pipeline1, Pipeline)
        assert len(pipeline1.steps) == 5

    def test_pipeline_with_different_degree_parameters(self):
        config = {
            "steps": {
                "expand_features": {
                    "PolynomialFeatures": {
                        "degree": 3
                    }
                },
                "stdscaler": {
                    "StandardScaler": {
                        "with_mean": True,
                        "with_std": True
                    }
                },
                "model": "artifacts/model.pkl"
            }
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonc", delete=False
        ) as temp:
            json.dump(config, temp)
            temp_path = temp.name

        try:
            pipeline = PipelineCreator.create_pipeline_from_file(temp_path)
            assert isinstance(pipeline, Pipeline)
            assert len(pipeline.steps) == 3

            poly_step = pipeline.steps[0][1]
            assert poly_step.degree == 3
        finally:
            os.unlink(temp_path)

    def test_pipeline_without_quantile_transformer(self):
        config = {
            "steps": {
                "stdscaler": {
                    "StandardScaler": {
                        "with_mean": True,
                        "with_std": True
                    }
                },
                "model": "artifacts/model.pkl"
            }
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonc", delete=False
        ) as temp:
            json.dump(config, temp)
            temp_path = temp.name

        try:
            pipeline = PipelineCreator.create_pipeline_from_file(temp_path)
            assert isinstance(pipeline, Pipeline)
            step_names = [step[0] for step in pipeline.steps]
            assert "qtransf" not in step_names
            assert "stdscaler" in step_names
        finally:
            os.unlink(temp_path)

    def test_pipeline_with_uniform_distribution(self):
        config = {
            "steps": {
                "qtransf": {
                    "QuantileTransformer": {
                        "output_distribution": "uniform"
                    }
                },
                "model": "artifacts/model.pkl"
            }
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonc", delete=False
        ) as temp:
            json.dump(config, temp)
            temp_path = temp.name

        try:
            pipeline = PipelineCreator.create_pipeline_from_file(temp_path)
            qtransf_step = pipeline.steps[0][1]
            assert qtransf_step.output_distribution == "uniform"
        finally:
            os.unlink(temp_path)

    def test_pipeline_without_standard_scaler(self):
        config = {
            "steps": {
                "expand_features": {
                    "PolynomialFeatures": {
                        "degree": 2
                    }
                },
                "model": "artifacts/model.pkl"
            }
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonc", delete=False
        ) as temp:
            json.dump(config, temp)
            temp_path = temp.name

        try:
            pipeline = PipelineCreator.create_pipeline_from_file(temp_path)
            step_names = [step[0] for step in pipeline.steps]
            assert "stdscaler" not in step_names
        finally:
            os.unlink(temp_path)

    def test_minimal_pipeline(self):
        config = {
            "steps": {
                "model": "artifacts/model.pkl"
            }
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonc", delete=False
        ) as temp:
            json.dump(config, temp)
            temp_path = temp.name

        try:
            pipeline = PipelineCreator.create_pipeline_from_file(temp_path)
            assert isinstance(pipeline, Pipeline)
            assert len(pipeline.steps) == 1
            assert pipeline.steps[0][0] == "model"
        finally:
            os.unlink(temp_path)

    def test_fit_predict_with_different_pipelines(
        self, config_path: str, dataset_dataframe: pd.DataFrame
    ):
        from api_mlops_project.dataframe_checker import DataFrameChecker

        checker = DataFrameChecker(dataset_dataframe.head(20))
        validated_df = checker.pipeline_checker()

        pipeline1 = PipelineCreator.create_pipeline_from_file(config_path)
        pipeline1.fit(validated_df)
        predictions1 = pipeline1.predict(validated_df)

        config2 = {
            "steps": {
                "stdscaler": {
                    "StandardScaler": {
                        "with_mean": True,
                        "with_std": True
                    }
                },
                "model": "artifacts/model.pkl"
            }
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonc", delete=False
        ) as temp:
            json.dump(config2, temp)
            temp_path2 = temp.name

        try:
            pipeline2 = PipelineCreator.create_pipeline_from_file(temp_path2)
            pipeline2.fit(validated_df)
            predictions2 = pipeline2.predict(validated_df)

            assert len(predictions1) == len(predictions2)
            assert all(p in [-1, 1] for p in predictions1)
            assert all(p in [-1, 1] for p in predictions2)
        finally:
            os.unlink(temp_path2)

    def test_partial_pipeline_variations(self, pipeline: Pipeline):
        partial1 = PipelineCreator.create_partial_pipeline(pipeline)
        assert "model" not in [s[0] for s in partial1.steps]

        simple_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", OneClassSVM()),
        ])
        partial2 = PipelineCreator.create_partial_pipeline(simple_pipeline)
        assert len(partial2.steps) == 1
        assert partial2.steps[0][0] == "scaler"

    def test_multiple_polynomial_features(self):
        config = {
            "steps": {
                "expand_features": {
                    "PolynomialFeatures": {
                        "degree": 2
                    }
                },
                "poly_feature": {
                    "PolynomialFeatures": {
                        "degree": 3
                    }
                },
                "model": "artifacts/model.pkl"
            }
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonc", delete=False
        ) as temp:
            json.dump(config, temp)
            temp_path = temp.name

        try:
            pipeline = PipelineCreator.create_pipeline_from_file(temp_path)
            assert len(pipeline.steps) == 3
            assert pipeline.steps[0][1].degree == 2
            assert pipeline.steps[1][1].degree == 3
        finally:
            os.unlink(temp_path)

    def test_pipeline_step_order_preserved(self):
        config = {
            "steps": {
                "stdscaler": {
                    "StandardScaler": {
                        "with_mean": True,
                        "with_std": True
                    }
                },
                "expand_features": {
                    "PolynomialFeatures": {
                        "degree": 2
                    }
                },
                "model": "artifacts/model.pkl"
            }
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonc", delete=False
        ) as temp:
            json.dump(config, temp)
            temp_path = temp.name

        try:
            pipeline = PipelineCreator.create_pipeline_from_file(temp_path)
            step_names = [step[0] for step in pipeline.steps]
            assert step_names.index("stdscaler") < step_names.index("expand_features")
            assert step_names.index("expand_features") < step_names.index("model")
        finally:
            os.unlink(temp_path)
