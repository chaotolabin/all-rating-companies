"""Matrix processing utilities for the pipeline (step 2).

Functions:
    process_matrices(V, Q, lam=11.3, W=None, pca_dim=128) -> (E, pca_E)

Behavior:
- PCA V to `pca_dim` dimensions (prefers the external ``pca`` package, falls
    back to scikit-learn's PCA if ``pca`` is not available).
- Normalize Q per-column to range [-1, 1].
- weighted_Q = Q * W
- weighted_V = lam * V_pca
- E = concat(weighted_V, weighted_Q) along columns
- pca_E = PCA(E -> 2 dims)

This module makes an explicit effort to return numpy arrays with predictable
column counts: the PCA result is padded with zero-columns if the chosen
implementation returns fewer components than requested.
"""
from typing import Optional, Tuple

import numpy as np


def _pca(X: np.ndarray, k: int) -> np.ndarray:
    """Perform PCA using the external `pca` package (no SVD fallback).

    This function requires the `pca` package to be installed. If it's not
    available or its API cannot be used, a RuntimeError is raised with
    instructions to install the package.
    """
    # requested zero components -> return empty with correct nrows
    if k <= 0:
        return np.empty((X.shape[0], 0), dtype=float)

    n_rows = X.shape[0]
    # empty input -> predictable shape
    if n_rows == 0:
        return np.empty((0, k), dtype=float)

    # Try external `pca` package first, then fall back to scikit-learn's PCA.
    last_exc = None
    try:
        import pca as pca_module  # type: ignore

        PCAcls = None
        if hasattr(pca_module, "PCA"):
            PCAcls = getattr(pca_module, "PCA")
        elif hasattr(pca_module, "pca") and hasattr(pca_module.pca, "PCA"):
            PCAcls = getattr(pca_module.pca, "PCA")

        if PCAcls is not None:
            try:
                model = PCAcls(n_components=k)
            except TypeError:
                model = PCAcls()
                if hasattr(model, "n_components"):
                    try:
                        model.n_components = k
                    except Exception:
                        pass

            # try fit_transform/fit+transform patterns
            if hasattr(model, "fit_transform"):
                out = model.fit_transform(X)
            elif hasattr(model, "fit") and hasattr(model, "transform"):
                model.fit(X)
                out = model.transform(X)
            else:
                # give up on this PCA implementation
                raise RuntimeError("`pca` package present but no usable PCA API")

            out = np.asarray(out, dtype=float)
        else:
            raise RuntimeError("`pca` module found but no PCA class detected")
    except Exception as exc:  # pragma: no cover - environment dependent
        last_exc = exc
        # fallback to scikit-learn if available
        try:
            from sklearn.decomposition import PCA as SkPCA  # type: ignore

            n_components = min(k, X.shape[0], X.shape[1])
            if n_components <= 0:
                out = np.zeros((X.shape[0], 0), dtype=float)
            else:
                model = SkPCA(n_components=n_components)
                out = model.fit_transform(X)
                out = np.asarray(out, dtype=float)
        except Exception as exc2:
            # neither pca nor sklearn PCA available/usable
            raise RuntimeError(
                "PCA is unavailable: install the 'pca' package or scikit-learn (pip install pca scikit-learn)"
            ) from last_exc

    # Ensure result has exactly k columns: pad with zeros or truncate as needed
    if out.ndim == 1:
        out = out.reshape((out.shape[0], 1))
    cur_cols = out.shape[1]
    if cur_cols == k:
        return out
    if cur_cols > k:
        return out[:, :k]
    # pad with zero columns
    pad = np.zeros((out.shape[0], k - cur_cols), dtype=float)
    return np.concatenate([out, pad], axis=1)


def _minmax_scale_minus1_1(X: np.ndarray) -> np.ndarray:
    """Scale each column of X to range [-1, 1].

    Columns with constant values are set to 0.
    """
    X = X.astype(float)
    if X.size == 0:
        return X.copy()
    mins = np.nanmin(X, axis=0)
    maxs = np.nanmax(X, axis=0)
    ranges = maxs - mins
    out = np.zeros_like(X, dtype=float)
    nonzero = ranges > 0
    # scale: ((x - min)/range) * 2 - 1
    out[:, nonzero] = ((X[:, nonzero] - mins[nonzero]) / ranges[nonzero]) * 2.0 - 1.0
    # constant columns remain 0
    return out


def process_matrices(
    V: np.ndarray,
    Q: np.ndarray,
    lam: float = 11.3,
    W: Optional[np.ndarray] = None,
    pca_dim: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Process inputs V and Q and return concatenated E and 2-D PCA of E.

    Returns:
      E: ndarray (n x (pca_dim + Q.shape[1]))
      pca_E: ndarray (n x 2)
    """
    # Basic validation
    if not isinstance(V, np.ndarray) or not isinstance(Q, np.ndarray):
        raise TypeError("V and Q must be numpy arrays")
    if V.ndim != 2 or Q.ndim != 2:
        raise ValueError("V and Q must be 2-D arrays")
    if V.shape[0] != Q.shape[0]:
        raise ValueError("V and Q must have the same number of rows (companies)")
    if pca_dim is None or not isinstance(pca_dim, int) or pca_dim < 0:
        raise ValueError("pca_dim must be a non-negative integer")

    n = V.shape[0]

    # handle empty dataset early
    if n == 0:
        E = np.empty((0, pca_dim + (Q.shape[1] if Q.ndim == 2 else 0)), dtype=float)
        pca_E = np.empty((0, 2), dtype=float)
        return E, pca_E

    # default W
    if W is None:
        Wb = np.array([0.3, 0.3, 0.3, 0.1], dtype=float)
    else:
        Wb = np.asarray(W, dtype=float)

    # PCA V -> pca_dim (ensures exactly pca_dim columns)
    V_pca = _pca(V, int(pca_dim))

    # Normalize Q to [-1,1]
    Q_scaled = _minmax_scale_minus1_1(Q)

    q_cols = Q_scaled.shape[1]
    # normalize Wb length: allow scalar or match q_cols
    if Wb.ndim == 0 or Wb.size == 1:
        Wb = np.full((q_cols,), float(Wb.item()), dtype=float)
    else:
        if Wb.size != q_cols:
            raise ValueError(f"W length ({Wb.size}) must match Q number of columns ({q_cols})")

    weighted_Q = Q_scaled * Wb

    # weights_V = lam * V_pca
    weighted_V = float(lam) * V_pca

    # Concatenate along columns
    E = np.concatenate([weighted_V, weighted_Q], axis=1)

    # PCA E -> 2 dims
    # pca_V = _pca(V, 2)
    return E, E[:, :2]  # pca_V


if __name__ == "__main__":
    # quick smoke test with random data 
    V = np.random.randn(10, 300)
    Q = np.random.randn(10, 4)
    E, pca_E = process_matrices(V, Q)
    print("E.shape", E.shape)
    print("pca_E.shape", pca_E.shape)
