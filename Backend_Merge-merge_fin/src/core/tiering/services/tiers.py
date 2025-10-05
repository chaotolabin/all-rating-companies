"""
Functional Tiers Service - Simple and efficient tier computation.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Union, Optional, Tuple
import pandas as pd
import numpy as np
import json
import hashlib
from datetime import datetime

from ....config import config
from ..strategies.cluster import ClusterAlgorithm
from ..utils.boundaries import Boundaries
from ..utils.persistent_cache import PersistentCache
from ..utils.preprocess import inverse_scaling, inverse_scaling_params

Mode = Literal["high_good", "low_good"]


def _to_python(v: Any) -> Any:
    """Convert numpy scalars to Python types for JSON serialization."""
    try:
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
    except Exception:
        pass
    return v


def make_cache_key(sector: str, cluster_label: Optional[int],
                   indicators: List[str], algorithm: str,
                   weights: Optional[List[float]] = None) -> str:
    """Generate cache key for tier results (sorted by indicator name).

    We sort (indicator, weight) pairs by indicator to ensure stable keys.
    """
    if weights is None:
        weights_sorted = None
        indicators_sorted = sorted(indicators)
    else:
        pairs = list(zip(indicators, weights))
        pairs.sort(key=lambda x: x[0])
        indicators_sorted = [p[0] for p in pairs]
        weights_sorted = [p[1] for p in pairs]

    parts = [sector, str(cluster_label if cluster_label is not None else "all"), "+".join(indicators_sorted), algorithm]
    if weights_sorted is not None:
        parts.append("w=" + "+".join([str(float(w)) for w in weights_sorted]))
    key_str = "_".join(parts)
    return hashlib.md5(key_str.encode()).hexdigest()[:16]


def _create_synthetic_indicator(df: pd.DataFrame, indicators: List[str], 
                               weights: Optional[List[float]] = None) -> Tuple[np.ndarray, np.ndarray, str]:
    """Create synthetic indicator from multiple indicators with weights."""
    if len(indicators) == 1:
        indicator = indicators[0]
        original = df[indicator].astype(float).to_numpy()
        normalized_col = f"{indicator}_normalized"
        if normalized_col in df.columns:
            normalized = df[normalized_col].astype(float).to_numpy()
        else:
            normalized = original  # Fallback to original if no normalized version
        return original, normalized, indicator
    
    # Check all indicators exist
    missing = [f for f in indicators if f not in df.columns]
    if missing:
        raise ValueError(f"Indicators not found in data: {missing}")
    
    # Default weights
    if weights is None:
        weights = [1.0] * len(indicators)
    
    if len(weights) != len(indicators):
        raise ValueError(f"Weights length {len(weights)} != indicators length {len(indicators)}")
    
    # Weighted average for original values
    vals = df[indicators].astype(float)
    weighted_sum = np.sum(vals * np.array(weights), axis=1)
    total_weight = np.sum(weights)
    synthetic_original = (weighted_sum / total_weight).to_numpy()
    
    # Weighted average for normalized values
    normalized_indicators = [f"{ind}_normalized" for ind in indicators]
    available_normalized = [col for col in normalized_indicators if col in df.columns]
    
    if available_normalized:
        vals_normalized = df[available_normalized].astype(float)
        # Adjust weights for available normalized columns
        available_weights = [weights[i] for i, col in enumerate(normalized_indicators) if col in df.columns]
        weighted_sum_normalized = np.sum(vals_normalized * np.array(available_weights), axis=1)
        total_weight_normalized = np.sum(available_weights)
        synthetic_normalized = (weighted_sum_normalized / total_weight_normalized).to_numpy()
    else:
        synthetic_normalized = synthetic_original  # Fallback to original
    
    # Create name
    name = "_".join(indicators)
    
    return synthetic_original, synthetic_normalized, name


def compute(values: np.ndarray, values_normalized: np.ndarray, indicator_name: str, 
           k: int = 8, mode: str = "high_good", algorithm: str = "kmeans",
           scaling_params_file: Optional[str] = None,
           eps: Optional[float] = None,
           min_samples: Optional[int] = None,
           bandwidth: Optional[float] = None) -> Tuple[List[str], List[Tuple[float, float]]]:
    """
    Core tier computation function.
    
    Args:
        values: 1D array of original values for boundaries
        values_normalized: 1D array of normalized values for clustering
        indicator_name: Name of the indicator
        k: Number of clusters (default 8)
        mode: "high_good" or "low_good"
        algorithm: Clustering algorithm ("kmeans", "dbscan", "meanshift")
    
    Returns:
        Tuple of (labels, boundaries)
    """
    if len(values) == 0 or len(values_normalized) == 0:
        return [], []
    
    # Remove NaN values
    valid_mask = ~np.isnan(values_normalized)
    if not np.any(valid_mask):
        return [], []
    
    clean_values_normalized = values_normalized[valid_mask]
    clean_values = values[valid_mask]
    
    # Initialize clustering algorithm (with optional parameters)
    cluster_algo = ClusterAlgorithm(algorithm=algorithm, eps=eps, min_samples=min_samples, bandwidth=bandwidth)
    
    # Cluster the normalized data
    labels, centers_normalized = cluster_algo.cluster(clean_values_normalized, k=k)

    # Derive inverse-scaling params from the pair (clean_values, clean_values_normalized)
    # Use config to determine method; default to "minmax"
    norm_method = getattr(config, 'normalization', 'minmax')
    params = inverse_scaling_params(clean_values, clean_values_normalized, norm_method)
    # Wrap in feature-keyed dict for inverse_scaling signature
    params_wrapped: Dict[str, Any] = {indicator_name: {**params, 'method': params['method']}}
    # Inverse-scale centers back to original domain from centers_normalized
    centers = inverse_scaling(np.asarray(centers_normalized, dtype=float), indicator_name, params_wrapped)
    
    # Determine effective k and labels for boundary computation
    k_effective = k
    labels_for_boundary = labels
    if cluster_algo.get_algorithm_name() != "kmeans":
        # For algorithms that ignore k (dbscan/meanshift), use actual cluster count
        try:
            k_effective = int(centers.shape[0]) if hasattr(centers, 'shape') else len(centers)
            if k_effective <= 0:
                return [], []
        except Exception:
            return [], []
        # For DBSCAN, exclude noise (-1)
        try:
            if isinstance(labels, np.ndarray) and labels.size > 0 and np.any(labels == -1):
                labels_for_boundary = labels[labels != -1]
        except Exception:
            labels_for_boundary = labels

    # Compute boundaries using centers and mode
    boundaries = cluster_algo.compute_boundaries(clean_values, labels_for_boundary, centers, k=k_effective, mode=mode)
    
    if not boundaries:
        return [], []
    
    # Generate tier labels based on mode
    tier_labels = []
    for i in range(len(boundaries)):
        if mode == "high_good":
            # Higher values are better: T8 (best) to T1 (worst)
            tier_labels.append(f"T{8-i}")
        else:
            # Lower values are better: T1 (best) to T8 (worst)
            tier_labels.append(f"T{i+1}")
    
    return tier_labels, boundaries


def load_data(sector: Optional[str] = None, cluster_label: Optional[int] = None,
              indicators: Optional[List[str]] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Load preprocessed data using PersistentCache.
    
    Args:
        sector: Specific sector to load (A-U), None for all sectors
        cluster_label: Specific cluster label to filter, None for all
        indicators: List of indicators to include
    
    Returns:
        Tuple of (main_data, outliers_data)
    """
    cache = PersistentCache()
    
    if sector:
        # Load specific sector
        result = cache.get(sector)
        if result is None:
            raise FileNotFoundError(f"Failed to load data for sector {sector}")
        
        df, outliers_df = result
        
        # Filter by cluster_label if specified
        if cluster_label is not None and "cluster_label" in df.columns:
            df = df[df["cluster_label"] == cluster_label].copy()
        
        # Select required columns
        required_cols = ["taxcode", "cluster_label", "sector_unique_id", "yearreport"]
        if indicators:
            # Add indicators and their normalized versions
            for indicator in indicators:
                if indicator in df.columns:
                    required_cols.append(indicator)
                normalized_col = f"{indicator}_normalized"
                if normalized_col in df.columns:
                    required_cols.append(normalized_col)
        
        # Keep only available columns
        available_cols = [col for col in required_cols if col in df.columns]
        df = df[available_cols].copy()
        
        return df, outliers_df
    
    else:
        # Load all sectors A-U
        all_data = []
        all_outliers = []
        
        for sector_char in "ABCDEFGHIJKLMNOPQRSTU":
            result = cache.get(sector_char)
            if result is not None:
                df, outliers_df = result
                all_data.append(df)
                if outliers_df is not None:
                    all_outliers.append(outliers_df)
        
        if not all_data:
            raise FileNotFoundError("No sector data found")
        
        main_df = pd.concat(all_data, ignore_index=True)
        outliers_df = pd.concat(all_outliers, ignore_index=True) if all_outliers else None
        
        # Select required columns
        required_cols = ["taxcode", "cluster_label", "sector_unique_id", "yearreport"]
        if indicators:
            # Add indicators and their normalized versions
            for indicator in indicators:
                if indicator in main_df.columns:
                    required_cols.append(indicator)
                normalized_col = f"{indicator}_normalized"
                if normalized_col in main_df.columns:
                    required_cols.append(normalized_col)
        
        # Keep only available columns
        available_cols = [col for col in required_cols if col in main_df.columns]
        main_df = main_df[available_cols].copy()
        
        return main_df, outliers_df


def match_tier_company(tier_labels: List[str], boundaries: List[Tuple[float, float]], 
                      df: pd.DataFrame, indicator_name: str, 
                      outliers_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Match companies to tiers based on indicator values.
    
    Args:
        tier_labels: List of tier labels (T1-T8)
        boundaries: List of boundary tuples
        df: Main dataframe with company data
        indicator_name: Name of the indicator column
        outliers_df: Optional outliers dataframe
    
    Returns:
        DataFrame with taxcode, sector_unique_id, yearreport, indicator, indicator_label
    """
    if indicator_name not in df.columns:
        raise ValueError(f"Indicator {indicator_name} not found in data")
    
    # Combine main data and outliers
    if outliers_df is not None:
        combined_df = pd.concat([df, outliers_df], ignore_index=True)
    else:
        combined_df = df.copy()
    
    # Extract required columns
    result_cols = ["taxcode", "sector_unique_id", "yearreport", indicator_name]
    available_cols = [col for col in result_cols if col in combined_df.columns]
    
    if not available_cols:
        raise ValueError("No required columns found in data")
    
    result_df = combined_df[available_cols].copy()
    result_df["indicator"] = indicator_name
    
    # Assign tier labels based on boundaries
    indicator_values = result_df[indicator_name].astype(float)
    tier_assignments = []
    
    for value in indicator_values:
        if pd.isna(value):
            tier_assignments.append(None)
            continue
        
        # Find appropriate tier based on boundaries
        tier_assigned = None
        for i, (lower, upper) in enumerate(boundaries):
            # Handle lower bound
            if lower == "-inf":
                lower_val = float('-inf')
            else:
                lower_val = float(lower)
            
            # Handle upper bound
            if upper == "inf":
                upper_val = float('inf')
            else:
                upper_val = float(upper)

            if lower_val <= value <= upper_val:
                tier_assigned = tier_labels[i]
                break
        
        tier_assignments.append(tier_assigned)
    
    result_df["indicator_label"] = tier_assignments
    
    # Remove rows with null indicator_label
    result_df = result_df.dropna(subset=["indicator_label"])
    
    return result_df


def compute_tiers_all(indicators: List[str], weights: Optional[List[float]] = None,
                     k: int = 8, algorithm: str = "kmeans",
                     scaling_params_file: Optional[str] = None,
                     eps: Optional[float] = None,
                     min_samples: Optional[int] = None,
                     bandwidth: Optional[float] = None) -> Dict[str, Any]:
    """
    Compute tiers for all sectors.
    
    Args:
        indicators: List of indicators to combine
        weights: Optional weights for indicators
        k: Number of clusters
        algorithm: Clustering algorithm
    
    Returns:
        Dictionary with tier results and metadata
    """
    # Prepare cache paths and try cache-first
    cache_key = make_cache_key("all_sector", None, indicators, algorithm, weights)
    cache_dir = Path("cache/tiers")
    cache_dir.mkdir(parents=True, exist_ok=True)
    result_file = cache_dir / f"{cache_key}.csv"
    metadata_file = cache_dir / f"{cache_key}_meta.json"

    tier_labels_list: List[str] = []
    boundaries: List[Tuple[float, float]] = []

    if result_file.exists() and metadata_file.exists():
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        companies_df = pd.read_csv(result_file)
        tier_labels_list = list(metadata.get("tier_labels", []))
        boundaries = metadata.get("boundaries", [])
    else:
        # Load all data and compute
        df, outliers_df = load_data(indicators=indicators)
        synthetic_original, synthetic_normalized, indicator_name = _create_synthetic_indicator(df, indicators, weights)
        df[indicator_name] = synthetic_original
        mode = config.GOOD_BAD_MAPPING.get(indicator_name, "high_good")
        tier_labels_list, boundaries = compute(synthetic_original, synthetic_normalized, indicator_name, k, mode, algorithm, scaling_params_file, eps=eps, min_samples=min_samples, bandwidth=bandwidth)
        if not tier_labels_list:
            raise ValueError("Failed to compute tiers")
        result_df = match_tier_company(tier_labels_list, boundaries, df, indicator_name, outliers_df)
        result_df.to_csv(result_file, index=False)
        companies_df = result_df
        metadata = {
            "cache_key": cache_key,
            "indicators": indicators,
            "weights": weights,
            "algorithm": algorithm,
            "k": k,
            "mode": mode,
            "tier_labels": tier_labels_list,
            "boundaries": boundaries,
            "result_file": str(result_file),
            "timestamp": datetime.now().isoformat(),
            "data_shape": companies_df.shape
        }
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2, default=_to_python)
        logging.getLogger(__name__).info(f"Tiers computed and saved: {result_file}")

    # Build tier_labels payload: list of { "Tn": { count, companies } }
    tier_payload: List[Dict[str, Any]] = []
    if "indicator_label" in companies_df.columns:
        # iterate in order of tier_labels_list if available, else by groupby order
        labels_iter = tier_labels_list if tier_labels_list else sorted(companies_df["indicator_label"].unique().tolist())
        for tl in labels_iter:
            grp = companies_df[companies_df["indicator_label"] == tl]
            tier_payload.append({str(tl): {"count": int(len(grp)), "tiers_companies": grp.to_dict(orient="records")}})
        # Debug log counts per tier
        try:
            counts_map = {str(item_key): item_val.get("count", 0) for d in tier_payload for item_key, item_val in d.items()}
            logging.getLogger(__name__).debug(f"Tier counts (all): {counts_map}")
        except Exception:
            pass

    return {
        "tier_labels": tier_payload,
        "boundaries": boundaries,
        "metadata": metadata
    }


def compute_tiers_sector(sector: str, indicators: List[str], 
                        weights: Optional[List[float]] = None,
                        cluster_label: Optional[int] = None,
                        k: int = 8, algorithm: str = "kmeans",
                        scaling_params_file: Optional[str] = None,
                        eps: Optional[float] = None,
                        min_samples: Optional[int] = None,
                        bandwidth: Optional[float] = None) -> Dict[str, Any]:
    """
    Compute tiers for specific sector.
    
    Args:
        sector: Sector code (A-U)
        indicators: List of indicators to combine
        weights: Optional weights for indicators
        cluster_label: Optional cluster label to filter
        k: Number of clusters
        algorithm: Clustering algorithm
    
    Returns:
        Dictionary with tier results and metadata
    """
    # Prepare cache paths and try cache-first
    cache_key = make_cache_key(sector, cluster_label, indicators, algorithm, weights)
    cache_dir = Path("cache/tiers")
    cache_dir.mkdir(parents=True, exist_ok=True)
    result_file = cache_dir / f"{cache_key}.csv"
    metadata_file = cache_dir / f"{cache_key}_meta.json"

    tier_labels_list: List[str] = []
    boundaries: List[Tuple[float, float]] = []

    if result_file.exists() and metadata_file.exists():
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        companies_df = pd.read_csv(result_file)
        tier_labels_list = list(metadata.get("tier_labels", []))
        boundaries = metadata.get("boundaries", [])
    else:
        # Load sector data and compute
        df, outliers_df = load_data(sector=sector, cluster_label=cluster_label, indicators=indicators)
        synthetic_original, synthetic_normalized, indicator_name = _create_synthetic_indicator(df, indicators, weights)
        df[indicator_name] = synthetic_original
        mode = config.GOOD_BAD_MAPPING.get(indicator_name, "high_good")
        tier_labels_list, boundaries = compute(synthetic_original, synthetic_normalized, indicator_name, k, mode, algorithm, scaling_params_file, eps=eps, min_samples=min_samples, bandwidth=bandwidth)
        if not tier_labels_list:
            raise ValueError("Failed to compute tiers")
        result_df = match_tier_company(tier_labels_list, boundaries, df, indicator_name, outliers_df)
        result_df.to_csv(result_file, index=False)
        companies_df = result_df
        metadata = {
            "cache_key": cache_key,
            "sector": sector,
            "cluster_label": cluster_label,
            "indicators": indicators,
            "weights": weights,
            "algorithm": algorithm,
            "k": k,
            "mode": mode,
            "tier_labels": tier_labels_list,
            "boundaries": boundaries,
            "result_file": str(result_file),
            "timestamp": datetime.now().isoformat(),
            "data_shape": companies_df.shape
        }
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2, default=_to_python)
        logging.getLogger(__name__).info(f"Tiers computed and saved: {result_file}")

    # Build tier_labels payload: list of { "Tn": { count, companies } }
    tier_payload: List[Dict[str, Any]] = []
    if "indicator_label" in companies_df.columns:
        labels_iter = tier_labels_list if tier_labels_list else sorted(companies_df["indicator_label"].unique().tolist())
        for tl in labels_iter:
            grp = companies_df[companies_df["indicator_label"] == tl]
            tier_payload.append({str(tl): {"count": int(len(grp)), "tiers_companies": grp.to_dict(orient="records")}})
        # Debug log counts per tier
        try:
            counts_map = {str(item_key): item_val.get("count", 0) for d in tier_payload for item_key, item_val in d.items()}
            logging.getLogger(__name__).debug(f"Tier counts (sector={sector}, cluster_label={cluster_label}): {counts_map}")
        except Exception:
            pass

    return {
        "tier_labels": tier_payload,
        "boundaries": boundaries,
        "metadata": metadata
    }