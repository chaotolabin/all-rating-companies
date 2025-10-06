"""
Clustering request validator - Handles parameter parsing and validation.
Single responsibility: Input validation only.
"""
from typing import Any, Dict, List
import numpy as np


def validate_and_parse(body: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parse and validate clustering request parameters.
    
    Returns:
        Validated parameters dictionary
        
    Raises:
        ValueError: For invalid parameters
    """
    params = {}
    
    # Validate k parameter
    params["k_list"] = parse_k_parameter(body.get("k"))
    
    # Validate lambda parameter
    params["lam"] = parse_lambda_parameter(
        body.get("lambda", body.get("lam", 11.3))
    )
    
    # Validate PCA dimension
    params["pca_dim"] = parse_pca_dim(body.get("pca_dim", 128))
    
    # Validate weight matrix W
    params["W"] = parse_weight_matrix(body.get("W"))
    
    # Parse other parameters (no validation needed)
    params["force_from_files"] = bool(body.get("force_from_files", True))
    params["dataset_id"] = str(body.get("dataset_id", "default"))
    params["data_company"] = body.get("data_company")
    params["level_value"] = parse_level_value(body.get("level_value"))
    params["industry_field_req"] = body.get("industry_field")
    params["year"] = parse_year(body.get("year"))
    
    return params


def parse_k_parameter(k_raw) -> List[int]:
    """Parse k parameter (single int or list of ints)."""
    k_list: List[int] = []
    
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
                raise ValueError("'k' must be a positive integer")
            k_list = [k_single]
        except (ValueError, TypeError):
            raise ValueError("'k' must be a positive integer or a list of them")
    
    return k_list


def parse_lambda_parameter(lam_raw) -> float:
    """Parse lambda parameter."""
    try:
        return float(lam_raw)
    except (ValueError, TypeError):
        raise ValueError("'lambda' must be a number")


def parse_pca_dim(pca_dim_raw) -> int:
    """Parse PCA dimension parameter."""
    try:
        pca_dim = int(pca_dim_raw)
    except (ValueError, TypeError):
        raise ValueError("'pca_dim' must be an integer")
    
    if not (2 <= pca_dim <= 1024):
        raise ValueError("'pca_dim' must be in [2, 1024]")
    
    return pca_dim


def parse_weight_matrix(W_raw):
    """Parse weight matrix W."""
    if W_raw is None:
        return None
    
    try:
        return np.asarray(W_raw, dtype=float)
    except (ValueError, TypeError):
        raise ValueError("'W' must be a list of numbers")


def parse_level_value(level_value_raw):
    """Parse level_value parameter."""
    if isinstance(level_value_raw, (str, bytes)):
        return [str(level_value_raw)]
    
    if not isinstance(level_value_raw, list):
        return None
    
    if len(level_value_raw) == 0:
        return None
    
    return level_value_raw


def parse_year(year_raw):
    """Parse year parameter."""
    if year_raw is None:
        return None
    
    try:
        return int(year_raw)
    except (ValueError, TypeError):
        return None