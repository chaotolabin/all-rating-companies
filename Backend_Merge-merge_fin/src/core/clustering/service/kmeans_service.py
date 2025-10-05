"""Thin wrapper that runs k-means using scikit-learn.

This module exposes a simple `kmeans` function that delegates to
``sklearn.cluster.KMeans`` (or ``MiniBatchKMeans`` when requested). It
returns a dict with keys identical to the original interface.
"""
from typing import Optional, Dict
import numpy as np

# import sklearn classes at module import time so the function body has no imports
_SKLEARN_AVAILABLE = False
_SKKM = None
_SKMINIBATCH = None
try:
    from sklearn.cluster import KMeans as _SKKM
    from sklearn.cluster import MiniBatchKMeans as _SKMINIBATCH
    _SKLEARN_AVAILABLE = True
except Exception:
    _SKLEARN_AVAILABLE = False


class KMeansService:
    """Service class wrapper for k-means clustering functionality."""

    def __init__(self):
        """Initialize the KMeansService."""
        if not _SKLEARN_AVAILABLE:
            raise RuntimeError(
                "scikit-learn is required for KMeansService (pip install scikit-learn)"
            )

    def kmeans(
        self,
        E: np.ndarray,
        k: int,
        *,
        use_minibatch: bool = False,
        n_init: int = 10,
        max_iter: int = 300,
        random_state: Optional[int] = None,
    ) -> Dict:
        """Cluster rows of E into k clusters using scikit-learn.

        Returns dict with keys: 'centers', 'labels', 'inertia', 'n_iter'.
        """
        if not isinstance(E, np.ndarray):
            E = np.asarray(E, dtype=float)
        if E.ndim != 2:
            raise ValueError("E must be a 2-D array")

        model_cls = _SKMINIBATCH if use_minibatch else _SKKM
        model = model_cls(n_clusters=k, n_init=n_init, max_iter=max_iter, random_state=random_state)
        labels = model.fit_predict(E)
        centers = model.cluster_centers_
        inertia = float(model.inertia_)
        n_iter = int(getattr(model, "n_iter_", -1))

        return {"centers": centers, "labels": labels, "inertia": inertia, "n_iter": n_iter}
    
# def kmeans(
#     E: np.ndarray,
#     k: int,
#     *,
#     use_minibatch: bool = False,
#     n_init: int = 10,
#     max_iter: int = 300,
#     random_state: Optional[int] = None,
# ) -> Dict:
#     """Cluster rows of E into k clusters using scikit-learn.

#     Returns dict with keys: 'centers', 'labels', 'inertia', 'n_iter'.
#     """
#     # sklearn classes are imported at module import time; ensure availability
#     if not _SKLEARN_AVAILABLE:
#         raise RuntimeError(
#             "scikit-learn is required for core.kmeans (pip install scikit-learn)"
#         )

#     if not isinstance(E, np.ndarray):
#         E = np.asarray(E, dtype=float)
#     if E.ndim != 2:
#         raise ValueError("E must be a 2-D array")

#     model_cls = _SKMINIBATCH if use_minibatch else _SKKM
#     model = model_cls(n_clusters=k, n_init=n_init, max_iter=max_iter, random_state=random_state)
#     labels = model.fit_predict(E)
#     centers = model.cluster_centers_
#     inertia = float(model.inertia_)
#     n_iter = int(getattr(model, "n_iter_", -1))

#     return {"centers": centers, "labels": labels, "inertia": inertia, "n_iter": n_iter}


if __name__ == "__main__":
    # basic demo
    rng = np.random.default_rng(0)
    X = np.vstack([
        rng.normal(loc=-5, scale=1.0, size=(50, 2)),
        rng.normal(loc=5, scale=1.0, size=(50, 2)),
    ])
    res = KMeansService.kmeans(X, 2, n_init=5, random_state=0)
    print("inertia", res["inertia"], "centers", res["centers"].shape)
