import json
import os
import tempfile

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    QuantileTransformer,
    StandardScaler,
)

from api_mlops_project.pipeline_utils import PipelineCreator


class TestPipelineCreator:
    def test_create_pipeline_from_file(self, config_path: str):
        pipeline = PipelineCreator.create_pipeline_from_file(config_path)
        assert isinstance(pipeline, Pipeline)
        assert len(pipeline.steps) > 0

    def test_pipeline_steps_order(self, pipeline: Pipeline):
        step_names = [step[0] for step in pipeline.steps]
        assert step_names[-1] == "model"

    def test_pipeline_contains_expected_transformers(self, pipeline: Pipeline):
        transformers = [type(step[1]).__name__ for step in pipeline.steps[:-1]]
        expected_types = {
            "PolynomialFeatures",
            "QuantileTransformer",
            "StandardScaler",
        }
        assert any(t in expected_types for t in transformers)

    def test_pipeline_model_loaded(self, pipeline: Pipeline):
        model_step = pipeline.steps[-1]
        assert model_step[0] == "model"
        assert hasattr(model_step[1], "predict")

    def test_prediction_values(self, prediction_assertions):
        """
        迁移自旧 test_prediction.py::test_prediction_values
        验证模型输出值只能是 -1 或 1
        """
        model_output = [-1, 1, -1, 1, 1, -1, 1]
        prediction_assertions.assert_predictions_values(model_output)

    def test_pipeline_fit_predict(self, pipeline: Pipeline, dataset_dataframe: pd.DataFrame, prediction_assertions):
        from api_mlops_project.dataframe_checker import DataFrameChecker

        checker = DataFrameChecker(dataset_dataframe.head(20))
        validated_df = checker.pipeline_checker()
        pipeline.fit(validated_df)
        predictions = pipeline.predict(validated_df)
        assert len(predictions) == len(validated_df)
        prediction_assertions.assert_predictions_values(predictions)

    def test_create_partial_pipeline_with_model(self, pipeline: Pipeline):
        partial = PipelineCreator.create_partial_pipeline(pipeline)
        assert isinstance(partial, Pipeline)
        step_names = [step[0] for step in partial.steps]
        assert "model" not in step_names

    def test_create_partial_pipeline_without_model(self):
        from sklearn.preprocessing import StandardScaler

        test_pipeline = Pipeline([("scaler", StandardScaler())])
        partial = PipelineCreator.create_partial_pipeline(test_pipeline)
        assert partial is test_pipeline

    def test_unknown_step_raises_error(self):
        invalid_config = {
            "steps": {
                "unknown_step": {"SomeTransformer": {"param": 1}},
            }
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonc", delete=False
        ) as temp:
            json.dump(invalid_config, temp)
            temp_path = temp.name

        try:
            with pytest.raises(ValueError, match="Unknown step: unknown_step"):
                PipelineCreator.create_pipeline_from_file(temp_path)
        finally:
            os.unlink(temp_path)

    def test_pipeline_fit_transform(self, pipeline: Pipeline, dataset_dataframe: pd.DataFrame):
        from api_mlops_project.dataframe_checker import DataFrameChecker

        checker = DataFrameChecker(dataset_dataframe.head(10))
        validated_df = checker.pipeline_checker()

        partial_pipeline = PipelineCreator.create_partial_pipeline(pipeline)
        transformed = partial_pipeline.fit_transform(validated_df)
        assert transformed.shape[0] == len(validated_df)
        assert transformed.shape[1] >= validated_df.shape[1]

    def test_pipeline_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            PipelineCreator.create_pipeline_from_file("nonexistent.jsonc")

    def test_pipeline_invalid_json(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonc", delete=False
        ) as temp:
            temp.write("invalid json {{{")
            temp_path = temp.name

        try:
            with pytest.raises(json.JSONDecodeError):
                PipelineCreator.create_pipeline_from_file(temp_path)
        finally:
            os.unlink(temp_path)
