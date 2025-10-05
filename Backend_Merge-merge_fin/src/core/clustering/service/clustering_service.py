"""
Clustering service for handling clustering operations.
Separates clustering logic from API routes for better maintainability.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ...config import config
from ...utils.logger import get_logger
from ...utils.validators import RequestValidator
from ..pipeline.pipeline_service import PipelineService
from .kmeans_service import KMeansService
from .metrics_service import MetricsService

logger = get_logger(__name__)


class ClusteringService:
    """Service for handling clustering operations and company enrichment."""

    def __init__(self):
        """Initialize the clustering service."""
        self.kmeans_service = KMeansService()
        self.metrics_service = MetricsService()
        self.validator = RequestValidator()

    def validate_clustering_request(
        self, body: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        Validate clustering request parameters.

        Args:
            body: Request body dictionary

        Returns:
            Tuple of (validated_params, error_message)
        """
        try:
            # Validate k parameter
            k_raw = body.get("k")
            k_list = self.validator.validate_k_parameter(k_raw)

            # Validate other parameters
            lam = float(body.get("lambda", body.get("lam", 11.3)))
            pca_dim = self.validator.validate_pca_dim(body.get("pca_dim", 128))
            W = self.validator.validate_weights(body.get("W"))

            # Parse other parameters
            force_from_files = bool(body.get("force_from_files", True))
            dataset_id = str(body.get("dataset_id", "default"))
            data_company = body.get("data_company")
            level_value = self.validator.validate_level_value(body.get("level_value"))
            industry_field_req = body.get("industry_field")
            year = self.validator.validate_year(body.get("year"))

            validated_params = {
                "k_list": k_list,
                "lam": lam,
                "pca_dim": pca_dim,
                "W": W,
                "force_from_files": force_from_files,
                "dataset_id": dataset_id,
                "data_company": data_company,
                "level_value": level_value,
                "industry_field_req": industry_field_req,
                "year": year,
            }

            return validated_params, None

        except ValueError as e:
            return {}, str(e)

    def run_clustering_pipeline(
        self, params: Dict[str, Any], pipeline_service: PipelineService
    ) -> Dict[str, Any]:
        """
        Run the complete clustering pipeline.

        Args:
            params: Validated parameters
            pipeline_service: Pipeline service instance

        Returns:
            Clustering results dictionary
        """
        try:
            # Step 1: Run preprocessing
            E, pca_2d, taxcodes, sizes = pipeline_service.run_preprocessing(
                lam=params["lam"],
                pca_dim=params["pca_dim"],
                W=params["W"],
                data_company=params["data_company"],
                force_from_files=params["force_from_files"],
                level_value=params["level_value"],
                year=params["year"],
            )

            n_samples = int(E.shape[0])
            if n_samples == 0:
                raise ValueError("No data available after preprocessing")

            # Step 2: Run clustering for each k value
            km_results, metrics_list = self._run_clustering_for_k_values(
                E, params["k_list"]
            )

            # Step 3: Choose best k
            best_idx = self.metrics_service.choose_best_k(metrics_list)
            best_k = int(params["k_list"][best_idx])
            best_labels = km_results[best_idx]["labels"]

            # Step 4: Enrich with company data
            companies_map, industry_by_index, chosen_ind_field, labels_csv_path = (
                pipeline_service.enrich_companies(
                    taxcodes, best_labels, pca_2d, sizes, params["industry_field_req"]
                )
            )

            # Step 5: Build response
            metrics_best = metrics_list[best_idx]
            response = {
                "dataset_id": params["dataset_id"],
                "level_value": params["level_value"],
                "best_k": int(best_k),
                "n_samples": len(companies_map),
                "companies": companies_map,
                "industryCodes": sorted(
                    list({c for c in industry_by_index if c and c != "Unknown"})
                ),
                "industry_field": chosen_ind_field,
                "metrics": metrics_list,
                "metrics_best": metrics_best,
                "labels_csv": labels_csv_path,
            }

            return response

        except Exception as e:
            logger.error(f"Error in clustering pipeline: {e}")
            raise

    def _run_clustering_for_k_values(
        self, E: np.ndarray, k_list: List[int]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Run clustering for multiple k values.

        Args:
            E: Preprocessed data matrix
            k_list: List of k values to try

        Returns:
            Tuple of (km_results, metrics_list)
        """
        km_results: List[Dict[str, Any]] = []
        metrics_list: List[Dict[str, Any]] = []

        for k in k_list:
            # Run KMeans clustering
            km_result = self.kmeans_service.cluster(
                E, k=k, n_init=10, max_iter=300, random_state=0
            )
            labels_arr = km_result["labels"]

            # Compute metrics
            metrics_vals = self.metrics_service.compute_metrics(E, labels_arr)

            # Count labels
            unique_lbls, counts = np.unique(labels_arr, return_counts=True)
            counts_by_label = {
                str(int(lbl)): int(cnt)
                for lbl, cnt in zip(unique_lbls.tolist(), counts.tolist())
            }

            metric_info = {
                "k": int(k),
                "inertia": float(km_result.get("inertia", 0.0)),
                "n_iter": int(km_result.get("n_iter", -1)),
                "counts_by_label": counts_by_label,
                **metrics_vals,
            }

            metrics_list.append(metric_info)
            km_results.append({"k": k, "km": km_result, "labels": labels_arr})

        return km_results, metrics_list
