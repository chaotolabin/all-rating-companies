"""
Cache utilities for tiering operations.
Pure functions for cache management.
"""

from __future__ import annotations

import json
import logging
import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.core.tiering.models.tier_range import TierRange


# Global cache storage
_cache: Dict[Tuple[str, str, Optional[int]], List[TierRange]] = {}
_all_cache: Dict[str, List[TierRange]] = {}
_metadata: Dict[str, Dict[str, Any]] = {}
_access_counts: Dict[str, int] = {}


def make_key(sector: str, indicator: str, group: Optional[int] = None) -> Tuple[str, str, Optional[int]]:
    """Create cache key."""
    return (sector, indicator, group)


def get(sector: str, indicator: str, group: Optional[int] = None) -> Optional[List[TierRange]]:
    """Get tiers from cache."""
    key = make_key(sector, indicator, group)
    if key in _cache:
        _access_counts[str(key)] = _access_counts.get(str(key), 0) + 1
        return _cache[key]
    return None


def set_tiers(sector: str, indicator: str, group: Optional[int], 
              tiers: List[TierRange], meta: Optional[Dict[str, Any]] = None) -> None:
    """Store tiers in cache."""
    key = make_key(sector, indicator, group)
    _cache[key] = tiers
    _metadata[str(key)] = meta or {}
    _metadata[str(key)]['timestamp'] = time.time()


def get_all(indicator: str) -> Optional[List[TierRange]]:
    """Get all tiers from cache."""
    if indicator in _all_cache:
        _access_counts[f"all_{indicator}"] = _access_counts.get(f"all_{indicator}", 0) + 1
        return _all_cache[indicator]
    return None


def set_all(indicator: str, tiers: List[TierRange], 
            meta: Optional[Dict[str, Any]] = None) -> None:
    """Store all tiers in cache."""
    _all_cache[indicator] = tiers
    _metadata[f"all_{indicator}"] = meta or {}
    _metadata[f"all_{indicator}"]['timestamp'] = time.time()


def clear() -> None:
    """Clear all caches."""
    global _cache, _all_cache, _metadata, _access_counts
    _cache.clear()
    _all_cache.clear()
    _metadata.clear()
    _access_counts.clear()


def stats() -> Dict[str, Any]:
    """Get cache statistics."""
    total_entries = len(_cache) + len(_all_cache)
    total_accesses = sum(_access_counts.values())
    
    return {
        'tier_entries': len(_cache),
        'all_entries': len(_all_cache),
        'total_entries': total_entries,
        'total_accesses': total_accesses,
        'access_counts': dict(_access_counts)
    }


# Persistent cache functions
def make_persistent_key(folder: str, indicators: List[str], 
                       k: int, algorithm: str, **kwargs) -> str:
    """Generate persistent cache key."""
    key_data = {
        'folder': str(folder),
        'indicators': sorted(indicators),
        'k': k,
        'algorithm': algorithm,
        **kwargs
    }
    key_str = json.dumps(key_data, sort_keys=True)
    return hashlib.md5(key_str.encode()).hexdigest()


def save_to_file(key: str, tiers: List[TierRange], 
                 cache_dir: Path = Path("cache/persistent")) -> None:
    """Save tiers to persistent file."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = cache_dir / f"{key}_tiers.json"
    tiers_data = [
        {
            'tier': tier.tier,
            'count': tier.count,
            'range': list(tier.range)
        }
        for tier in tiers
    ]
    
    with open(file_path, 'w') as f:
        json.dump(tiers_data, f, indent=2)


def load_from_file(key: str, 
                   cache_dir: Path = Path("cache/persistent")) -> Optional[List[TierRange]]:
    """Load tiers from persistent file."""
    file_path = cache_dir / f"{key}_tiers.json"
    
    if not file_path.exists():
        return None
    
    try:
        with open(file_path, 'r') as f:
            tiers_data = json.load(f)
        
        return [TierRange(**tier_data) for tier_data in tiers_data]
    except Exception as e:
        logging.getLogger(__name__).warning(f"Failed to load cached tiers {key}: {e}")
        return None


def cleanup_expired(max_age_hours: int = 24) -> int:
    """Clean up expired cache entries."""
    current_time = time.time()
    expired_keys = []
    
    for key_str, meta in _metadata.items():
        timestamp = meta.get('timestamp', 0)
        age_hours = (current_time - timestamp) / 3600
        
        if age_hours > max_age_hours:
            expired_keys.append(key_str)
    
    for key_str in expired_keys:
        # Remove from memory cache
        if key_str.startswith('all_'):
            indicator = key_str[4:]  # Remove 'all_' prefix
            if indicator in _all_cache:
                del _all_cache[indicator]
        else:
            # Parse key for tier cache
            try:
                key_tuple = eval(key_str)  # Simple parsing for tuple keys
                if key_tuple in _cache:
                    del _cache[key_tuple]
            except:
                pass
        
        del _metadata[key_str]
    
    return len(expired_keys)
