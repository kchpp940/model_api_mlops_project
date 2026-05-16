from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.feature_engineering_predict import FeatureEngPredict
from api_mlops_project.pipeline_utils import PipelineCreator


@dataclass
class PredictionResult:
    predictions: List[int]
    row_count: int
    source: str


class PredictionService:

    def __init__(self, config_path: str, default_data_path: str):
        self.config_path = config_path
        self.default_data_path = default_data_path
        self._pipeline: Pipeline = None

    def _get_pipeline(self) -> Pipeline:
        if self._pipeline is None:
            self._pipeline = PipelineCreator.create_pipeline_from_file(
                self.config_path
            )
        if self._pipeline is None:
            raise ValueError('Pipeline creation failed!')
        return self._pipeline

    def _validate_dataframe(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        if dataframe is None or dataframe.empty:
            raise ValueError('DataFrame is empty or None!')
        checker = DataFrameChecker(dataframe)
        return checker.pipeline_checker()

    def _predict(
        self, dataframe: pd.DataFrame, source: str
    ) -> PredictionResult:
        dataframe_input = self._validate_dataframe(dataframe)
        pipeline = self._get_pipeline()
        model_predict, _ = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline
        )
        return PredictionResult(
            predictions=model_predict.tolist(),
            row_count=len(dataframe_input),
            source=source,
        )

    def predict_single(self, json_data: Dict[str, Any]) -> PredictionResult:
        dataframe = pd.DataFrame(json_data, index=[0])
        return self._predict(dataframe, source='json_single')

    def predict_batch(self, json_data: Any) -> PredictionResult:
        dataframe = pd.DataFrame(json_data)
        return self._predict(dataframe, source='json_batch')

    def predict_from_path(self) -> PredictionResult:
        dataframe = DataLoader.read_data_dataframe(self.default_data_path)
        return self._predict(dataframe, source='default_path')

    def predict_from_file(self, file_path: str) -> PredictionResult:
        dataframe = DataLoader.read_data_dataframe(file_path)
        return self._predict(dataframe, source='upload_file')
