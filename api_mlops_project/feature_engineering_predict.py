from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from api_mlops_project.pipeline_utils import PipelineCreator


class PredictionPipeline:
    """
    A class that encapsulates a fitted feature engineering pipeline and a trained model
    for making predictions.

    This class ensures that feature engineering and model prediction are properly separated,
    and that the feature pipeline is only fitted once during initialization.

    Attributes:
        feature_pipeline (Pipeline): Fitted preprocessing pipeline for feature engineering.
        model: Trained model for making predictions.
    """

    def __init__(self, feature_pipeline: Pipeline, model):
        self.feature_pipeline = feature_pipeline
        self.model = model

    def predict(self, dataframe_input: pd.DataFrame):
        """
        Make predictions using the pre-fitted feature pipeline and trained model.

        Args:
            dataframe_input (pd.DataFrame): The input dataframe to process.

        Returns:
            tuple:
                - model_predict (np.array): The predictions of the model.
                - dataframe_output (pd.DataFrame): The updated dataframe containing the predictions.
        """
        engineered_features = self.feature_pipeline.transform(dataframe_input)
        model_predict = self.model.predict(engineered_features)

        dataframe_output = dataframe_input.copy()
        dataframe_output['svm_predict'] = model_predict

        return model_predict, dataframe_output

    @staticmethod
    def from_pipeline(pipeline: Pipeline, training_data: pd.DataFrame):
        """
        Create a PredictionPipeline from a full pipeline by fitting the feature steps
        on the provided training data and extracting the model.

        Args:
            pipeline (Pipeline): Full pipeline containing both preprocessing and model steps.
            training_data (pd.DataFrame): Data to fit the feature engineering pipeline.

        Returns:
            PredictionPipeline: An initialized PredictionPipeline ready for predictions.

        Raises:
            ValueError: If no feature engineering steps or model step is found in the pipeline.
        """
        feature_pipeline = PipelineCreator.create_partial_pipeline(pipeline)
        if len(feature_pipeline.steps) == 0:
            raise ValueError(
                "No feature engineering steps found in the pipeline. "
                "The pipeline must contain preprocessing steps before the 'model' step."
            )

        model_step = PipelineCreator.get_model_step(pipeline)
        if model_step is None:
            raise ValueError(
                "No model step found in the pipeline. "
                "Ensure the pipeline configuration contains a step named 'model'."
            )
        _, model = model_step

        feature_pipeline.fit(training_data)

        return PredictionPipeline(feature_pipeline, model)


class FeatureEngPredict:
    """
    A class responsible for processing a dataframe using a provided transformation pipeline
    and a partial pipeline creator to obtain predictions of model OneClassSVM

    Attributes:
        pipeline_transform (Pipeline): The transformation pipeline to process the data.
        partial_pipeline_creator (Any): The utility to create a partial pipeline based on the transformation pipeline.

    Methods:
        process_dataframe(dataframe_input: pd.DataFrame, pipeline_transform: Pipeline) -> Tuple[np.array, pd.DataFrame]:
            Processes the input dataframe and returns the model's predictions along with the updated dataframe.
    """

    def __init__(self, pipeline_transform, partial_pipeline_creator):

        self.pipeline_transform = pipeline_transform
        self.partial_pipeline_creator = partial_pipeline_creator

    @staticmethod
    def _extract_feature_pipeline(pipeline: Pipeline) -> Pipeline:
        feature_pipe = PipelineCreator.create_partial_pipeline(pipeline)
        if len(feature_pipe.steps) == 0:
            raise ValueError(
                "No feature engineering steps found in the pipeline. "
                "The pipeline must contain preprocessing steps before the 'model' step."
            )
        return feature_pipe

    @staticmethod
    def _extract_model(pipeline: Pipeline):
        model_step = PipelineCreator.get_model_step(pipeline)
        if model_step is None:
            raise ValueError(
                "No model step found in the pipeline. "
                "Ensure the pipeline configuration contains a step named 'model'."
            )
        _, model = model_step
        return model

    @staticmethod
    def process_dataframe(
        dataframe_input: pd.DataFrame, pipeline_transform: Pipeline
    ):

        """
        Processes the input dataframe using the transformation pipeline and returns the model's predictions
        along with an updated dataframe containing these predictions.

        The prediction is performed in two distinct steps:
        1. Feature engineering: Transform the input data using all steps before the 'model' step
        2. Model prediction: Feed the transformed features to the model for prediction

        Args:
            dataframe_input (pd.DataFrame): The input dataframe to process.
            pipeline_transform (Pipeline): The transformation pipeline to process the data.

        Returns:
            tuple:
                - model_predict (np.array): The predictions of the model.
                - dataframe_output (pd.DataFrame): The updated dataframe containing the predictions.

        Raises:
            ValueError: If no feature engineering steps or model step is found in the pipeline.
        """

        feature_pipeline = FeatureEngPredict._extract_feature_pipeline(
            pipeline_transform
        )
        engineered_features = feature_pipeline.transform(dataframe_input)

        model = FeatureEngPredict._extract_model(pipeline_transform)
        model_predict = model.predict(engineered_features)

        dataframe_output = dataframe_input.copy()
        dataframe_output['svm_predict'] = model_predict

        return model_predict, dataframe_output
