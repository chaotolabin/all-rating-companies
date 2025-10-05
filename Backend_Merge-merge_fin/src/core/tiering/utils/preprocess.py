"""
Optimized preprocessing utilities using numpy and numba for performance.
Single file containing all preprocessing functions.
"""

from __future__ import annotations

import logging
import json
from typing import List, Optional, Tuple, Dict, Any
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

try:
    from numba import jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


# Numba-optimized functions
@jit(nopython=True, cache=True)
def _clip_outliers_numba(x: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Numba-optimized outlier clipping."""
    return np.clip(x, lower, upper)


@jit(nopython=True, cache=True)
def _compute_iqr_bounds(x: np.ndarray) -> Tuple[float, float]:
    """Numba-optimized IQR bounds computation."""
    x_clean = x[~np.isnan(x)]
    if len(x_clean) == 0:
        return np.nan, np.nan
    
    x_sorted = np.sort(x_clean)
    n = len(x_sorted)
    
    q1_idx = int(0.25 * n)
    q3_idx = int(0.75 * n)
    
    q1 = x_sorted[q1_idx]
    q3 = x_sorted[q3_idx]
    
    iqr = q3 - q1
    if iqr == 0:
        return np.nan, np.nan
    
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    
    return lower, upper


@jit(nopython=True, cache=True)
def _compute_percentile_bounds(x: np.ndarray, percentile: float) -> Tuple[float, float]:
    """Numba-optimized percentile bounds computation."""
    x_clean = x[~np.isnan(x)]
    if len(x_clean) == 0:
        return np.nan, np.nan
    
    x_sorted = np.sort(x_clean)
    n = len(x_sorted)
    
    lower_idx = int(percentile / 100.0 * n)
    upper_idx = int((100 - percentile) / 100.0 * n)
    
    lower = x_sorted[lower_idx]
    upper = x_sorted[upper_idx]
    
    return lower, upper


@jit(nopython=True, cache=True)
def _minmax_scale_numba(x: np.ndarray) -> np.ndarray:
    """Numba-optimized MinMax scaling."""
    x_clean = x[~np.isnan(x)]
    if len(x_clean) == 0:
        return x
    
    x_min = np.min(x_clean)
    x_max = np.max(x_clean)
    
    if x_max == x_min:
        return np.zeros_like(x)
    
    return (x - x_min) / (x_max - x_min)


# Main preprocessing functions
def filter_years(df: pd.DataFrame, years: List[int], 
                 year_col: str = "yearreport") -> pd.DataFrame:
    """Filter dataframe by specified years."""
    if year_col not in df.columns:
        logging.getLogger(__name__).warning(f"Year column '{year_col}' not found in dataframe")
        return df

    filtered = df[df[year_col].isin(years)].copy()
    logging.getLogger(__name__).info(f"Filtered data from {len(df)} to {len(filtered)} rows")
    return filtered


def handle_nulls(df: pd.DataFrame, features: List[str], 
                 method: str = "skip") -> pd.DataFrame:
    """Handle null values in features."""
    df_proc = df.copy()
    
    if method == "skip":
        before = len(df_proc)
        # Remove rows where ANY of the specified features is null
        mask_all = df_proc[features].notna().all(axis=1)
        df_proc = df_proc[mask_all].copy()
        logging.getLogger(__name__).info(f"Null handling (skip): removed {before - len(df_proc)} rows with null values in features")
    elif method == "median":
        for f in features:
            if f in df_proc.columns:
                med = df_proc[f].median()
                df_proc[f] = df_proc[f].fillna(med)
                logging.getLogger(__name__).info(f"Filled nulls in {f} with median {med:.4f}")
    
    return df_proc


def compute_bounds(series: pd.Series, method: str = "iqr", 
                   percentile: float = 5.0) -> Tuple[Optional[float], Optional[float]]:
    """Compute outlier bounds for a pandas Series using optimized functions."""
    if method == "none" or series.dropna().empty:
        return None, None
    
    values = series.values.astype(np.float64)
    
    if method == "iqr":
        lower, upper = _compute_iqr_bounds(values)
    elif method == "percentile":
        lower, upper = _compute_percentile_bounds(values, percentile)
    else:
        return None, None
    
    if np.isnan(lower) or np.isnan(upper) or lower == upper:
        logging.getLogger(__name__).info(f"Skipping clipping: invalid bounds (lower={lower}, upper={upper})")
        return None, None

    return float(lower), float(upper)


def handle_outliers(df: pd.DataFrame, features: List[str],
                    method: str = "iqr", 
                    percentile: float = 5.0,
                    save_outliers: bool = False,
                    outliers_file: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Handle outliers in features using optimized functions."""
    df_proc = df.copy()
    outliers_data = []
    
    for f in features:
        if f not in df_proc.columns:
            continue
        
        s = df_proc[f]
        lower, upper = compute_bounds(s, method, percentile)
        
        if lower is not None and upper is not None:
            values = s.values.astype(np.float64)
            clipped_values = _clip_outliers_numba(values, lower, upper)
            
            # Identify outliers
            outlier_mask = (values < lower) | (values > upper)
            num_clipped = int(np.sum(outlier_mask))
            
            if num_clipped > 0 and save_outliers:
                # Collect outlier information
                outlier_indices = np.where(outlier_mask)[0]
                for idx in outlier_indices:
                    outliers_data.append({
                        'feature': f,
                        'original_value': values[idx],
                        'clipped_value': clipped_values[idx],
                        'lower_bound': lower,
                        'upper_bound': upper,
                        'row_index': idx,
                        'method': method,
                        'percentile': percentile
                    })
            
            df_proc[f] = clipped_values
            logging.getLogger(__name__).info(f"Outliers clipped in {f}: {num_clipped} values to [{lower:.4f}, {upper:.4f}]")
    
    # Create outliers DataFrame
    outliers_df = None
    if outliers_data and save_outliers:
        outliers_df = pd.DataFrame(outliers_data)
        
        # Save outliers to CSV if file path provided
        if outliers_file:
            outliers_df.to_csv(outliers_file, index=False)
            logging.getLogger(__name__).info(f"Outliers saved to: {outliers_file}")
    
    return df_proc, outliers_df


def normalize(df: pd.DataFrame, features: List[str], 
              method: str = "minmax",
              save_params: bool = False,
              params_file: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalize features using specified method and save scaling parameters."""
    if method == "none":
        logging.getLogger(__name__).info("Normalization disabled. Skipping scaling.")
        return df, {}
    
    df_proc = df.copy()
    scaling_params = {}
    
    for f in features:
        if f in df_proc.columns:
            mask = df_proc[f].notna()
            norm_col = f"{f}_normalized"
            
            if mask.any():
                values = df_proc.loc[mask, f].values.astype(np.float64)
                
                if method == "minmax":
                    if NUMBA_AVAILABLE:
                        scaled = _minmax_scale_numba(values)
                        # Calculate parameters for inverse scaling
                        min_val = float(np.min(values))
                        max_val = float(np.max(values))
                        scaling_params[f] = {
                            'method': 'minmax',
                            'min': min_val,
                            'max': max_val,
                            'range': max_val - min_val
                        }
                    else:
                        scaler = MinMaxScaler()
                        scaled = scaler.fit_transform(values.reshape(-1, 1)).flatten()
                        scaling_params[f] = {
                            'method': 'minmax',
                            'min': float(scaler.data_min_[0]),
                            'max': float(scaler.data_max_[0]),
                            'range': float(scaler.data_max_[0] - scaler.data_min_[0])
                        }
                elif method == "std":
                    scaler = StandardScaler()
                    scaled = scaler.fit_transform(values.reshape(-1, 1)).flatten()
                    scaling_params[f] = {
                        'method': 'std',
                        'mean': float(scaler.mean_[0]),
                        'std': float(scaler.scale_[0])
                    }
                else:
                    raise ValueError(f"Unknown normalization method: {method}")
                
                out = np.full(shape=len(df_proc), fill_value=np.nan, dtype=float)
                out[mask.values] = scaled
                df_proc[norm_col] = out
                logging.getLogger(__name__).info(f"Normalized {f} ({method}): min={float(np.nanmin(out)):.4f}, max={float(np.nanmax(out)):.4f}")
            else:
                df_proc[norm_col] = np.nan
                logging.getLogger(__name__).info(f"Normalized {f}: all values are NaN, output NaN")
    
    # Save scaling parameters if requested
    if save_params and params_file and scaling_params:
        with open(params_file, 'w') as f:
            json.dump(scaling_params, f, indent=2)
        logging.getLogger(__name__).info(f"Scaling parameters saved to: {params_file}")
    
    return df_proc, scaling_params


def inverse_scaling(scaled_values: np.ndarray, feature: str, 
                   scaling_params: Dict[str, Any]) -> np.ndarray:
    """Inverse scaling to get original values from normalized values."""
    if feature not in scaling_params:
        raise ValueError(f"No scaling parameters found for feature: {feature}")
    
    params = scaling_params[feature]
    method = params['method']
    
    if method == 'minmax':
        min_val = params['min']
        max_val = params['max']
        # Inverse: original = scaled * (max - min) + min
        original = scaled_values * (max_val - min_val) + min_val
        return original
    
    elif method == 'std':
        mean_val = params['mean']
        std_val = params['std']
        # Inverse: original = scaled * std + mean
        original = scaled_values * std_val + mean_val
        return original
    
    else:
        raise ValueError(f"Unknown scaling method: {method}")


def inverse_scaling_params(values: np.ndarray,
                           values_normalized: np.ndarray,
                           method: str) -> Dict[str, Any]:
    """Derive inverse-scaling parameters from data for a given method.

    Args:
        values: Original values array (1D)
        values_normalized: Normalized values array (1D) corresponding to values
        method: One of "none", "minmax", "std"

    Returns:
        Dict of parameters compatible with inverse_scaling for a single feature.
    """
    if method == "none":
        return {"method": "none"}
    if method == "minmax":
        # Recover min/max from original data domain
        vmin = float(np.nanmin(values))
        vmax = float(np.nanmax(values))
        # Guard: handle degenerate case
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            # Fallback using normalized pair to avoid div by zero
            return {"method": "minmax", "min": 0.0, "max": 1.0}
        return {"method": "minmax", "min": vmin, "max": vmax}
    if method == "std":
        mean_val = float(np.nanmean(values))
        std_val = float(np.nanstd(values))
        if not np.isfinite(std_val) or std_val == 0.0:
            std_val = 1.0
        return {"method": "std", "mean": mean_val, "std": std_val}
    raise ValueError(f"Unknown normalization method: {method}")


def load_scaling_params(params_file: str) -> Dict[str, Any]:
    """Load scaling parameters from JSON file."""
    import json
    with open(params_file, 'r') as f:
        return json.load(f)


def preprocess(df: pd.DataFrame, features: Optional[List[str]] = None,
               years: Optional[List[int]] = None,
               null_method: str = "skip",
               outlier_method: str = "iqr",
               outlier_percentile: float = 5.0,
               normalize_method: str = "minmax",
               save_outliers: bool = True,
               outliers_file: Optional[str] = None,
               save_scaling_params: bool = False,
               scaling_params_file: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """Complete preprocessing pipeline for features using optimized functions."""
    df_proc = df.copy()
    
    # 1) Filter by years
    if years:
        df_proc = filter_years(df_proc, years)
    
    # 2) Get features - default to all quantitative features if not provided
    if features is None:
        # Exclude non-quantitative columns
        exclude_cols = {'taxcode', 'cluster_label', 'score', 'sector_unique_id', 'yearreport', 'length_report'}
        use_feats = [col for col in df_proc.columns if col not in exclude_cols]
        logging.getLogger(__name__).info(f"Using all quantitative features: {use_feats}")
    else:
        use_feats = [f for f in features if f in df_proc.columns]
    
    if not use_feats:
        logging.getLogger(__name__).warning("No valid features found.")
        return df_proc, None, {}
    
    # 3) Handle nulls
    df_proc = handle_nulls(df_proc, use_feats, null_method)
    
    # 4) Handle outliers
    df_proc, outliers_df = handle_outliers(
        df_proc, use_feats, outlier_method, outlier_percentile,
        save_outliers, outliers_file
    )
    
    # 5) Normalize features
    df_proc, scaling_params = normalize(
        df_proc, use_feats, normalize_method,
        save_scaling_params, scaling_params_file
    )
    
    return df_proc, outliers_df, scaling_params


# Vector processing functions for compatibility with strategies
def clip_outliers(X: np.ndarray, method: str = "iqr", 
                  percentile: float = 5.0) -> np.ndarray:
    """Handle outliers in a vector using optimized functions."""
    if X is None:
        return X
    
    x = np.asarray(X, dtype=np.float64).reshape(-1)
    if len(x) == 0 or method == "none":
        return x

    if method == "iqr":
        lower, upper = _compute_iqr_bounds(x)
        if not np.isnan(lower) and not np.isnan(upper):
            return _clip_outliers_numba(x, lower, upper)
    elif method == "percentile":
        lower, upper = _compute_percentile_bounds(x, percentile)
        if not np.isnan(lower) and not np.isnan(upper):
            return _clip_outliers_numba(x, lower, upper)

    return x


def scale_vector(X: np.ndarray) -> np.ndarray:
    """Normalize a vector using optimized MinMax scaling."""
    if X is None:
        return X
    
    x = np.asarray(X, dtype=np.float64).reshape(-1)
    if len(x) == 0:
        return x
    
    mask = np.isfinite(x)
    if not mask.any():
        return x
    
    if NUMBA_AVAILABLE:
        scaled = np.full_like(x, np.nan, dtype=np.float64)
        scaled[mask] = _minmax_scale_numba(x[mask])
        return scaled
    else:
        scaler = MinMaxScaler()
        scaled = np.full_like(x, np.nan, dtype=np.float64)
        scaled[mask] = scaler.fit_transform(x[mask].reshape(-1, 1)).flatten()
        return scaled
