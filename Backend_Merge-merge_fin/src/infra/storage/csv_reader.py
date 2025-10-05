"""
CSV reading utilities.
Handles CSV file reading with automatic delimiter detection and error handling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pandas as pd


class CSVReader:
    """Utility class for reading CSV files with automatic delimiter detection."""

    def read_csv_auto(self, path: str | Path) -> pd.DataFrame:
        """
        Read a CSV file with automatic delimiter detection.

        Args:
            path: Path to the CSV file

        Returns:
            DataFrame containing the CSV data

        Raises:
            FileNotFoundError: If the file doesn't exist
            pd.errors.EmptyDataError: If the file is empty
            pd.errors.ParserError: If the file cannot be parsed
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        try:
            # Try with automatic delimiter detection
            return pd.read_csv(path, sep=None, engine="python")
        except Exception as e:
            # Fallback to comma delimiter
            try:
                return pd.read_csv(path, sep=",", engine="python")
            except Exception:
                raise pd.errors.ParserError(f"Could not parse CSV file {path}: {e}")

    def read_folder_csvs(self, folder: str | Path) -> List[pd.DataFrame]:
        """
        Read all CSV files in a folder.

        Args:
            folder: Path to the folder containing CSV files

        Returns:
            List of DataFrames from all CSV files in the folder
        """
        folder = Path(folder)

        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")

        if not folder.is_dir():
            raise ValueError(f"Path is not a directory: {folder}")

        dataframes = []

        for csv_file in folder.glob("*.csv"):
            try:
                df = self.read_csv_auto(csv_file)
                dataframes.append(df)
            except Exception as e:
                # Log error but continue with other files
                print(f"Warning: Could not read {csv_file}: {e}")
                continue

        return dataframes

    def read_csv_with_validation(
        self, path: str | Path, required_columns: List[str] | None = None
    ) -> pd.DataFrame:
        """
        Read CSV file with column validation.

        Args:
            path: Path to the CSV file
            required_columns: List of required column names

        Returns:
            DataFrame containing the CSV data

        Raises:
            ValueError: If required columns are missing
        """
        df = self.read_csv_auto(path)

        if required_columns:
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")

        return df
