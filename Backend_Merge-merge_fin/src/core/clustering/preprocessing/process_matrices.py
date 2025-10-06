"""Matrix processing utilities for the pipeline (step 2).

Functions:
    process_matrices(V, Q, lam=11.3, W=None, pca_dim=128) -> (embeddings, pca_2d)

Behavior:
    - PCA V to `pca_dim` dimensions (prefers the external ``pca`` package, falls
      back to scikit-learn's PCA if ``pca`` is not available).
    - Normalize Q per-column to range [-1, 1].
    - weighted_Q = Q * W
    - weighted_V = lam * V_pca
    - embeddings = concat(weighted_V, weighted_Q) along columns
    - pca_2d = first two columns of the concatenated embeddings (deterministic 2D view)

This module makes an explicit effort to return numpy arrays with predictable
column counts: the PCA result is padded with zero-columns if the chosen
implementation returns fewer components than requested.
"""
import numpy as np
from typing import Optional, Tuple
import pca as pca_module  
from sklearn.decomposition import PCA as SkPCA 
from pathlib import Path
import os
try:
    from joblib import Parallel, delayed
    _HAS_JOBLIB = True
except Exception:
    _HAS_JOBLIB = False

def _pca(X: np.ndarray, k: int, cache_tag: Optional[str] = None, cache_dir: Optional[str] = None) -> np.ndarray:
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

    # If cache_tag provided, try loading a cached PCA result from disk first
    if cache_tag is not None:
        cache_base = Path(cache_dir) if cache_dir else Path("data") / "data_cluster"
        try:
            cache_base.mkdir(parents=True, exist_ok=True)
        except Exception:
            cache_base = None

        if cache_base is not None:
            npy_path = cache_base / f"{cache_tag}_pca_{k}.npy"
            txt_path = cache_base / f"{cache_tag}_pca_{k}.txt"
            try:
                if npy_path.exists():
                    arr = np.load(str(npy_path))
                    if isinstance(arr, np.ndarray) and arr.shape == (X.shape[0], k):
                        return arr.astype(float)
            except Exception:
                pass
            try:
                if txt_path.exists():
                    arr = np.loadtxt(str(txt_path), delimiter=',')
                    if arr.ndim == 1 and arr.size == X.shape[0] * k:
                        arr = arr.reshape((X.shape[0], k))
                    if isinstance(arr, np.ndarray) and arr.shape == (X.shape[0], k):
                        return arr.astype(float)
            except Exception:
                pass

    # For large datasets, prefer parallel aggregation approach (batch Gram matrices)
    def _compute_parallel_pca(X_arr: np.ndarray, k_comp: int, n_jobs: int = -1, n_batches: Optional[int] = None):
        """Compute PCA by aggregating per-batch sums and Gram matrices in parallel.

        Returns the transformed matrix shape (n_rows, k_comp).
        """
        n_rows, n_features = X_arr.shape
        # determine number of batches
        if n_batches is None:
            if _HAS_JOBLIB:
                cpu = os.cpu_count() or 1
                n_batches = min(max(1, cpu), 16)
            else:
                n_batches = 8

        # split into batches
        batches = np.array_split(X_arr, n_batches)

        def _batch_stats_local(b):
            b = b.astype(np.float64, copy=False)
            n_b = b.shape[0]
            s_b = np.sum(b, axis=0)
            G_b = b.T.dot(b)
            return n_b, s_b, G_b

        if _HAS_JOBLIB:
            results = Parallel(n_jobs=n_jobs)(delayed(_batch_stats_local)(b) for b in batches)
        else:
            results = [_batch_stats_local(b) for b in batches]

        total_n = 0
        total_sum = np.zeros((n_features,), dtype=np.float64)
        total_G = np.zeros((n_features, n_features), dtype=np.float64)
        for n_b, s_b, G_b in results:
            total_n += int(n_b)
            total_sum += s_b
            total_G += G_b

        if total_n == 0:
            return np.zeros((0, k_comp), dtype=float)

        mean = total_sum / total_n
        cov = (total_G - total_n * np.outer(mean, mean)) / max(1, (total_n - 1))

        # eigen-decompose covariance (symmetric)
        vals, vecs = np.linalg.eigh(cov)
        idx = np.argsort(vals)[::-1]
        vals = vals[idx]
        vecs = vecs[:, idx]
        top_vecs = vecs[:, :k_comp] if k_comp <= vecs.shape[1] else np.hstack([vecs, np.zeros((n_features, k_comp - vecs.shape[1]))])

        # transform batches in parallel
        def _transform_batch(b):
            b = b.astype(np.float64, copy=False)
            return (b - mean).dot(top_vecs)

        if _HAS_JOBLIB:
            transformed = Parallel(n_jobs=n_jobs)(delayed(_transform_batch)(b) for b in batches)
        else:
            transformed = [_transform_batch(b) for b in batches]

        return np.vstack(transformed)

    # decide when to use parallel method: large n rows
    out: Optional[np.ndarray]
    out = None
    try:
        use_parallel = X.shape[0] >= 5000 and _HAS_JOBLIB
    except Exception:
        use_parallel = False
    if use_parallel:
        try:
            out = _compute_parallel_pca(X, k)
        except Exception:
            out = None
        if out is not None:
            out = np.asarray(out, dtype=float)

    if out is None:
        # Try external `pca` package first, then fall back to scikit-learn's PCA.
        last_exc = None
        try:
    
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
                 # type: ignore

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
        # Save cache if requested
        if cache_tag is not None and 'out' in locals():
            try:
                if cache_base is not None:
                    np.save(str(npy_path), out)
            except Exception:
                pass
            try:
                if cache_base is not None:
                    np.savetxt(str(txt_path), out, delimiter=',', fmt='%.15f')
            except Exception:
                pass
        return out
    if cur_cols > k:
        ret = out[:, :k]
        if cache_tag is not None and 'cache_base' in locals() and cache_base is not None:
            try:
                np.save(str(npy_path), ret)
            except Exception:
                pass
            try:
                np.savetxt(str(txt_path), ret, delimiter=',', fmt='%.15f')
            except Exception:
                pass
        return ret
    # pad with zero columns
    pad = np.zeros((out.shape[0], k - cur_cols), dtype=float)
    ret = np.concatenate([out, pad], axis=1)
    if cache_tag is not None and 'cache_base' in locals() and cache_base is not None:
        try:
            np.save(str(npy_path), ret)
        except Exception:
            pass
        try:
            np.savetxt(str(txt_path), ret, delimiter=',', fmt='%.15f')
        except Exception:
            pass
    return ret

# def feature_selection(X: np.ndarray, k: int) -> np.ndarray:
#     """
#     Unsupervised feature selection theo phương sai:
#     - Chọn k cột có variance lớn nhất.
#     - Trả về ma trận shape (n_samples, k).
#     - Nếu k <= 0: trả về (n, 0)
#     - Nếu số cột < k: pad thêm cột 0 để đủ k.
#     """
#     X = np.asarray(X, dtype=float)
#     n_rows, n_cols = X.shape[0], X.shape[1] if X.ndim == 2 else (X.shape[0], 0)

#     if k <= 0:
#         return np.empty((n_rows, 0), dtype=float)
#     if n_rows == 0:
#         return np.empty((0, k), dtype=float)
#     if n_cols == 0:
#         return np.zeros((n_rows, k), dtype=float)

#     # Xử lý NaN/Inf an toàn
#     X_safe = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

#     # Tính variance theo cột và chọn top-k
#     variances = np.var(X_safe, axis=0)
#     # argsort giảm dần
#     order = np.argsort(variances)[::-1]

#     if n_cols >= k:
#         out = X_safe[:, order[:k]]
#         return np.asarray(out, dtype=float)

#     # n_cols < k → lấy toàn bộ và pad 0
#     out = X_safe[:, order]  # (n, n_cols)
#     pad = np.zeros((n_rows, k - n_cols), dtype=float)
#     return np.concatenate([out, pad], axis=1)

# def _load_pca_from_json(pca_dim: int, n_samples: int) -> Optional[np.ndarray]:
#     """Load PCA results từ JSON file theo format mới (k-based)."""
#     try:
#         json_path = Path("data/data_cluster/embedding_pca_results.json")
#         if not json_path.exists():
#             return None
        
#         with open(json_path, 'r', encoding='utf-8') as f:
#             pca_data = json.load(f)
        
#         k_key = f"k_{pca_dim}"
        
#         # Kiểm tra xem k_value có tồn tại không
#         if k_key not in pca_data.get("pca_results", {}):
#             return None
        
#         # Lấy data cho k này
#         k_data = pca_data["pca_results"][k_key]
#         pca_matrix = np.array(k_data["data"], dtype=float)
        
#         # Kiểm tra shape có đúng không
#         expected_shape = (n_samples, pca_dim)
#         if pca_matrix.shape != expected_shape:
#             print(f"⚠️ Shape mismatch: expected {expected_shape}, got {pca_matrix.shape}")
#             return None
        
#         # Data trong JSON đã được scale *1000, convert về original
#         pca_matrix = pca_matrix / 1000.0
        
#         return pca_matrix
        
#     except Exception as e:
#         print(f"⚠️ Error loading PCA from JSON: {e}")
#         return None
    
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
    cache_tag: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Process inputs V and Q and return concatenated embeddings and a 2-D view.

    Returns:
      embeddings: ndarray (n x (pca_dim + Q.shape[1]))
      pca_2d: ndarray (n x 2)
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
        embeddings = np.empty((0, pca_dim + (Q.shape[1] if Q.ndim == 2 else 0)), dtype=float)
        pca_2d = np.empty((0, 2), dtype=float)
        return embeddings, pca_2d

    # default W
    if W is None:
        Wb = np.array([0.3, 0.3, 0.3, 0.1], dtype=float)
    else:
        Wb = np.asarray(W, dtype=float)

    # PCA V -> pca_dim (ensures exactly pca_dim columns)
    V_pca = _pca(V, int(pca_dim), cache_tag=cache_tag, cache_dir=cache_dir)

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
    embeddings = np.concatenate([weighted_V, weighted_Q], axis=1)

    # Deterministic 2-D view: take first two columns of the concatenated embeddings
    # Note: kept for client usage consistency; does not re-run PCA here.
    return embeddings, embeddings[:, :2]


if __name__ == "__main__":
    # quick smoke test with random data 
    V = np.random.randn(10, 1054)
    Q = np.random.randn(10, 4)
    embeddings, pca_2d = process_matrices(V, Q)
    print("embeddings.shape", embeddings.shape)
    print("pca_2d.shape", pca_2d.shape)
