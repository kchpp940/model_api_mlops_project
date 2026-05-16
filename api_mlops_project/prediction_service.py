import os
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from fastapi import UploadFile

from api_mlops_project.data_loader import DataLoader
from api_mlops_project.dataframe_checker import DataFrameChecker
from api_mlops_project.feature_engineering_predict import FeatureEngPredict
from api_mlops_project.pipeline_utils import PipelineCreator

CONFIG_PATH = 'artifacts/pipeline.jsonc'
OUTPUT_DIR = 'outputs'


class PredictionService:

    @staticmethod
    def save_uploaded_file(file: UploadFile) -> Tuple[str, str]:
        _, file_extension = os.path.splitext(file.filename)
        with tempfile.NamedTemporaryFile(
            suffix=file_extension, delete=False
        ) as temp:
            temp.write(file.file.read())
            temp_filename = temp.name
        return temp_filename, file_extension

    @staticmethod
    def load_dataframe(file_path: str) -> pd.DataFrame:
        dataframe = DataLoader.read_data_dataframe(file_path)
        if dataframe is None or dataframe.empty:
            raise ValueError('DataFrame is empty or None!')
        return dataframe

    @staticmethod
    def run_prediction(dataframe: pd.DataFrame) -> np.ndarray:
        checker = DataFrameChecker(dataframe)
        dataframe_input = checker.pipeline_checker()

        pipeline_transform = PipelineCreator.create_pipeline_from_file(
            CONFIG_PATH
        )
        if pipeline_transform is None:
            raise ValueError('Pipeline creation failed!')

        predictions, _ = FeatureEngPredict.process_dataframe(
            dataframe_input, pipeline_transform
        )
        return predictions

    @staticmethod
    def save_result_file(
        dataframe_output: pd.DataFrame,
        original_extension: str,
        input_filename: str,
    ) -> str:
        Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

        base_name = os.path.splitext(os.path.basename(input_filename))[0]
        output_filename = f'{base_name}_predictions{original_extension}'
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        format_map = {
            '.csv': lambda df, path: df.to_csv(path, index=False),
            '.json': lambda df, path: df.to_json(
                path, orient='records', indent=2
            ),
            '.parquet': lambda df, path: df.to_parquet(
                path, engine='pyarrow', index=False
            ),
        }

        ext = original_extension.lower()
        if ext in format_map:
            format_map[ext](dataframe_output, output_path)
        else:
            raise ValueError(f'Unsupported output format: {original_extension}')

        return output_path

    @staticmethod
    def cleanup_file(file_path: str) -> None:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)

    @classmethod
    def process_upload_and_predict(
        cls, file: UploadFile
    ) -> Tuple[np.ndarray, str]:
        temp_file_path, file_extension = cls.save_uploaded_file(file)
        output_path = None
        try:
            dataframe = cls.load_dataframe(temp_file_path)
            predictions = cls.run_prediction(dataframe)
            dataframe_with_predictions = dataframe.copy()
            dataframe_with_predictions['prediction'] = predictions
            output_path = cls.save_result_file(
                dataframe_with_predictions, file_extension, temp_file_path
            )
            return predictions, output_path
        except Exception:
            cls.cleanup_file(output_path)
            raise
        finally:
            cls.cleanup_file(temp_file_path)
