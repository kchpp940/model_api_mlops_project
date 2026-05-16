import os
import uuid
from enum import Enum
from typing import Optional

import pandas as pd


class FileFormat(str, Enum):
    CSV = 'csv'
    JSON = 'json'
    PARQUET = 'parquet'


class FileManager:
    def __init__(self, output_dir: str = 'output'):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _get_safe_filepath(self, filename: str) -> str:
        filepath = os.path.abspath(os.path.join(self.output_dir, filename))
        output_dir_abs = os.path.abspath(self.output_dir)
        if not filepath.startswith(output_dir_abs + os.sep) and filepath != output_dir_abs:
            raise ValueError('Invalid file path: path traversal detected')
        return filepath

    def _write_atomic(self, dataframe: pd.DataFrame, filepath: str, file_format: FileFormat):
        tmp_filepath = filepath + '.tmp'
        try:
            if file_format == FileFormat.CSV:
                dataframe.to_csv(tmp_filepath, index=False)
            elif file_format == FileFormat.JSON:
                dataframe.to_json(tmp_filepath, orient='records')
            elif file_format == FileFormat.PARQUET:
                dataframe.to_parquet(tmp_filepath, index=False, engine='pyarrow')
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
            os.replace(tmp_filepath, filepath)
        except Exception as e:
            if os.path.exists(tmp_filepath):
                try:
                    os.remove(tmp_filepath)
                except Exception:
                    pass
            raise e

    def save_predictions(
        self,
        original_dataframe: pd.DataFrame,
        predictions,
        file_format: FileFormat
    ) -> str:
        if len(original_dataframe) != len(predictions):
            raise ValueError('Prediction row count mismatch with original input')
        result_df = original_dataframe.copy()
        result_df['prediction'] = predictions
        filename = f"predictions_{uuid.uuid4().hex}.{file_format.value}"
        filepath = self._get_safe_filepath(filename)
        self._write_atomic(result_df, filepath, file_format)
        return filename

    def get_filepath_for_download(self, filename: str) -> Optional[str]:
        try:
            filepath = self._get_safe_filepath(filename)
        except ValueError:
            return None
        if not os.path.exists(filepath):
            return None
        if not os.path.isfile(filepath):
            return None
        return filepath

    def cleanup_file(self, filename: str):
        try:
            filepath = self._get_safe_filepath(filename)
        except ValueError:
            return
        if os.path.exists(filepath) and os.path.isfile(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass
