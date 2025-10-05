"""Clustering metrics helpers (silhouette, Calinski-Harabasz, Davies-Bouldin).

Centralizes metric computation so API and scripts share consistent logic.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

# Try importing scikit-learn metrics once and cache availability
_SK_AVAILABLE = False
try:
    from sklearn.metrics import (
        silhouette_score as _silhouette_score,  # type: ignore
        calinski_harabasz_score as _calinski_harabasz_score,  # type: ignore
        davies_bouldin_score as _davies_bouldin_score,  # type: ignore
    )
    _SK_AVAILABLE = True
except Exception:
    _SK_AVAILABLE = False


class MetricsService:
    """Service class for computing clustering metrics."""

    def __init__(self):
        """Initialize the MetricsService."""
        if not _SK_AVAILABLE:
            raise RuntimeError(
                "scikit-learn is required for MetricsService (pip install scikit-learn)"
            )

    def compute_cluster_metrics(self, E: np.ndarray, labels: np.ndarray) -> Dict[str, Optional[float]]:
        """Compute clustering quality metrics for labels over feature matrix E.

        Returns a dict with keys: silhouette, calinski_harabasz, davies_bouldin.
        If scikit-learn is unavailable or a metric fails, the value is None.
        """
        out: Dict[str, Optional[float]] = {
            "silhouette": None,
            "calinski_harabasz": None,
            "davies_bouldin": None,
        }

        # Basic shape checks
        try:
            E = np.asarray(E, dtype=float)
            labels = np.asarray(labels)
            if E.ndim != 2 or labels.ndim != 1 or E.shape[0] != labels.shape[0]:
                return out
            # Metrics require at least 2 clusters and minimally 3 samples (silhouette)
            unique_lbls = np.unique(labels)
            if unique_lbls.size < 2 or E.shape[0] < 3:
                return out
        except Exception:
            return out

        # Compute metrics with best-effort error isolation
        try:
            out["silhouette"] = float(_silhouette_score(E, labels, metric="euclidean"))
        except Exception:
            out["silhouette"] = None
        try:
            out["calinski_harabasz"] = float(_calinski_harabasz_score(E, labels))
        except Exception:
            out["calinski_harabasz"] = None
        try:
            out["davies_bouldin"] = float(_davies_bouldin_score(E, labels))
        except Exception:
            out["davies_bouldin"] = None

        return out


# def compute_cluster_metrics(E: np.ndarray, labels: np.ndarray) -> Dict[str, Optional[float]]:
#     """Compute clustering quality metrics for labels over feature matrix E.

#     Returns a dict with keys: silhouette, calinski_harabasz, davies_bouldin.
#     If scikit-learn is unavailable or a metric fails, the value is None.
#     """
#     out: Dict[str, Optional[float]] = {
#         "silhouette": None,
#         "calinski_harabasz": None,
#         "davies_bouldin": None,
#     }
#     if not _SK_AVAILABLE:
#         return out

#     # Basic shape checks
#     try:
#         E = np.asarray(E, dtype=float)
#         labels = np.asarray(labels)
#         if E.ndim != 2 or labels.ndim != 1 or E.shape[0] != labels.shape[0]:
#             return out
#         # Metrics require at least 2 clusters and minimally 3 samples (silhouette)
#         unique_lbls = np.unique(labels)
#         if unique_lbls.size < 2 or E.shape[0] < 3:
#             return out
#     except Exception:
#         return out

#     # Compute metrics with best-effort error isolation
#     try:
#         out["silhouette"] = float(_silhouette_score(E, labels, metric="euclidean"))
#     except Exception:
#         out["silhouette"] = None
#     try:
#         out["calinski_harabasz"] = float(_calinski_harabasz_score(E, labels))
#     except Exception:
#         out["calinski_harabasz"] = None
#     try:
#         out["davies_bouldin"] = float(_davies_bouldin_score(E, labels))
#     except Exception:
#         out["davies_bouldin"] = None

#     return out


__all__ = ["compute_cluster_metrics", "MetricsService"]
