"""
Request validation utilities.
Handles validation of API request parameters with proper error handling.
"""

from __future__ import annotations

from typing import List, Optional, Union

import numpy as np


class RequestValidator:
    """Utility class for validating API request parameters."""

    def validate_k_parameter(self, k_raw: any) -> List[int]:
        """
        Validate and parse k parameter (can be int or list of ints).

        Args:
            k_raw: Raw k parameter from request

        Returns:
            List of validated k values

        Raises:
            ValueError: If k parameter is invalid
        """
        k_list = []

        if isinstance(k_raw, (list, tuple)):
            try:
                k_list = [int(x) for x in k_raw if int(x) > 0]
            except (ValueError, TypeError):
                raise ValueError("'k' list must contain positive integers")

            if not k_list:
                raise ValueError("'k' list must not be empty")
        else:
            try:
                k_single = int(k_raw)
                if k_single <= 0:
                    raise ValueError("k must be positive")
                k_list = [k_single]
            except (ValueError, TypeError):
                raise ValueError("'k' must be a positive integer or a list of them")

        return k_list

    def validate_pca_dim(self, pca_dim: any) -> int:
        """
        Validate PCA dimension parameter.

        Args:
            pca_dim: PCA dimension parameter

        Returns:
            Validated PCA dimension

        Raises:
            ValueError: If PCA dimension is invalid
        """
        try:
            pca_dim = int(pca_dim)
        except (ValueError, TypeError):
            raise ValueError("'pca_dim' must be an integer")

        if not (2 <= pca_dim <= 1024):
            raise ValueError("'pca_dim' must be in [2, 1024]")

        return pca_dim

    def validate_weights(self, W: any) -> Optional[np.ndarray]:
        """
        Validate weights parameter.

        Args:
            W: Weights parameter (can be None, list, or array)

        Returns:
            Validated weights as numpy array or None

        Raises:
            ValueError: If weights are invalid
        """
        if W is None:
            return None

        try:
            W = np.asarray(W, dtype=float)
        except (ValueError, TypeError):
            raise ValueError("'W' must be a list of numbers")

        return W

    def validate_level_value(self, level_value: any) -> Optional[List[str]]:
        """
        Validate level_value parameter for sector filtering.

        Args:
            level_value: Level value parameter

        Returns:
            Validated level value as list of strings or None
        """
        if level_value is None:
            return None

        if isinstance(level_value, (str, bytes)):
            level_value = [str(level_value)]

        if not isinstance(level_value, list):
            return None

        # Empty list means no filter (select all)
        if len(level_value) == 0:
            return None

        return [str(x) for x in level_value]

    def validate_year(self, year: any) -> Optional[int]:
        """
        Validate year parameter.

        Args:
            year: Year parameter

        Returns:
            Validated year as integer or None

        Raises:
            ValueError: If year is invalid
        """
        if year is None:
            return None

        try:
            year = int(year)
            if year < 1900 or year > 2100:
                raise ValueError("Year must be between 1900 and 2100")
            return year
        except (ValueError, TypeError):
            raise ValueError("'year' must be a valid integer")

    def validate_k_neighbors(self, k: any) -> int:
        """
        Validate k neighbors parameter for KNN.

        Args:
            k: K neighbors parameter

        Returns:
            Validated k neighbors value

        Raises:
            ValueError: If k neighbors is invalid
        """
        try:
            k = int(k)
            if k <= 0:
                raise ValueError("k must be positive")
            return k
        except (ValueError, TypeError):
            raise ValueError("k must be a positive integer")

    def validate_feature_name(self, feature: str) -> str:
        """
        Validate feature name parameter.

        Args:
            feature: Feature name

        Returns:
            Validated feature name

        Raises:
            ValueError: If feature name is invalid
        """
        if not isinstance(feature, str):
            raise ValueError("Feature name must be a string")

        if not feature.strip():
            raise ValueError("Feature name cannot be empty")

        return feature.strip()

    def validate_algorithm(self, algorithm: str) -> str:
        """
        Validate clustering algorithm parameter.

        Args:
            algorithm: Algorithm name

        Returns:
            Validated algorithm name

        Raises:
            ValueError: If algorithm is invalid
        """
        valid_algorithms = {"kmeans", "dbscan", "meanshift"}

        if not isinstance(algorithm, str):
            raise ValueError("Algorithm must be a string")

        algorithm = algorithm.lower().strip()

        if algorithm not in valid_algorithms:
            raise ValueError(f"Algorithm must be one of: {', '.join(valid_algorithms)}")

        return algorithm

    def validate_output_format(self, format_str: str) -> str:
        """
        Validate output format parameter.

        Args:
            format_str: Output format string

        Returns:
            Validated output format

        Raises:
            ValueError: If output format is invalid
        """
        valid_formats = {"json", "csv"}

        if not isinstance(format_str, str):
            raise ValueError("Output format must be a string")

        format_str = format_str.lower().strip()

        if format_str not in valid_formats:
            raise ValueError(
                f"Output format must be one of: {', '.join(valid_formats)}"
            )

        return format_str
