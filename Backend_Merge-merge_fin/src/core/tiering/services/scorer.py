"""
Scoring service: score companies for a list of indicators (optionally weighted),
using precomputed tier boundaries. Falls back to computing tiers when missing.
"""

import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from ....config import config
from .tiers import compute_tiers_all, compute_tiers_sector, make_cache_key


def _find_tier_for_value(value: float, tier_labels: List[str], boundaries: List[List[Any]]) -> Optional[str]:
    for i, (lower, upper) in enumerate(boundaries):
        if lower == "-inf":
            lower_val = float("-inf")
        else:
            lower_val = float(lower)
        if upper == "inf":
            upper_val = float("inf")
        else:
            upper_val = float(upper)
        if lower_val <= value <= upper_val:
            return tier_labels[i]
    return None


def _load_cached_boundaries(sector: Optional[str], cluster_label: Optional[int],
                            indicators: List[str], weights: Optional[List[float]],
                            algorithm: str) -> Optional[Dict[str, Any]]:
    # Look for metadata produced by compute_* in cache/tiers
    key = make_cache_key(sector if sector else "all_sector", cluster_label, indicators, algorithm, weights)
    meta_path = (config.project_root / "cache" / "tiers" / f"{key}_meta.json") if hasattr(config, 'project_root') else None
    try:
        if meta_path and meta_path.exists():
            import json
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            return {"tier_labels": meta.get("tier_labels", []), "boundaries": meta.get("boundaries", [])}
    except Exception:
        pass
    return None


def score_companies(companies: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Score list of companies against tiers built from indicators/weights per item.

    Input company format per request spec:
    {
      "taxcode": str,
      "sector": Optional[str],
      "cluster_label": Optional[int],
      "indicators": List[str],
      "weights": Optional[List[float]]
    }
    """
    if not companies:
        return []

    results: List[Dict[str, Any]] = []

    for company in companies:
        sector = company.get("sector")
        cluster_label = company.get("cluster_label")
        indicators = company.get("indicators") or []
        weights = company.get("weights")
        algorithm = getattr(config, 'default_algorithm', 'kmeans')

        if not indicators or not isinstance(indicators, list):
            logging.getLogger(__name__).warning(f"Company {company.get('taxcode')} missing indicators; skipping")
            continue
        if weights is not None and len(weights) != len(indicators):
            logging.getLogger(__name__).warning(f"Company {company.get('taxcode')} weights length mismatch; ignoring weights")
            weights = None

        # Try load cached tiers first
        cached = _load_cached_boundaries(sector, cluster_label, indicators, weights, algorithm)
        if cached is None:
            # Compute now
            if sector:
                comp_res = compute_tiers_sector(sector=sector, indicators=indicators, weights=weights, cluster_label=cluster_label, algorithm=algorithm)
            else:
                comp_res = compute_tiers_all(indicators=indicators, weights=weights, algorithm=algorithm)
            tier_labels = [str(list(t.keys())[0]) for t in comp_res.get("tier_labels", [])]
            boundaries = comp_res.get("boundaries", [])
        else:
            tier_labels = [str(list(t.keys())[0]) for t in cached.get("tier_labels", [])]
            boundaries = cached["boundaries"]

        # Score synthetic indicator if multiple
        # Here we require the caller to provide a numeric value for each indicator to be scored.
        # Since the request format changed, we assume indicators values are present in the top-level company dict.
        scores: List[Dict[str, Any]] = []
        if len(indicators) == 1:
            name = indicators[0]
            val = company.get(name)
            if val is None and isinstance(company.get("features"), dict):
                val = company.get("features", {}).get(name)
            if val is not None and tier_labels and boundaries:
                tier = _find_tier_for_value(float(val), tier_labels, boundaries)
                if tier:
                    scores.append({"indicator": name, "tier": tier})
        else:
            # Synthetic weighted average
            used_weights = weights if weights is not None else [1.0] * len(indicators)
            vals: List[float] = []
            wts: List[float] = []
            for ind, w in zip(indicators, used_weights):
                v = company.get(ind)
                if v is None and isinstance(company.get("features"), dict):
                    v = company.get("features", {}).get(ind)
                if v is None:
                    continue
                vals.append(float(v))
                wts.append(float(w))
            if vals and wts and tier_labels and boundaries:
                syn = float(np.dot(np.asarray(vals, dtype=float), np.asarray(wts, dtype=float)) / max(1e-12, float(np.sum(wts))))
                tier = _find_tier_for_value(syn, tier_labels, boundaries)
                if tier:
                    scores.append({"indicator": "+".join(indicators), "tier": tier})

        if scores:
            results.append({
                "taxcode": company.get("taxcode"),
                "sector": sector,
                "cluster_label": cluster_label,
                "scores": scores
            })

    return results
