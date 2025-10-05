"""
Simplified persistent cache for preprocessed data using CSV format.
Optimized for lazy loading and efficient metadata management.
"""

import json
import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Tuple
import pandas as pd
from datetime import datetime

# Import here to avoid circular imports
from .io import read_sector_data
from .preprocess import preprocess


class PersistentCache:
    """Simplified persistent cache using CSV format with JSON metadata."""
    
    def __init__(self, cache_dir: Union[str, Path] = None):
        if cache_dir is None:
            project_root = Path(__file__).parent.parent.parent.parent.parent
            self.cache_dir = project_root / "cache" / "preprocessed"
        else:
            self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
    
    def _make_key(self, sector: str, folder: str, null_method: str, 
                  outlier_method: str, normalize_method: str, 
                  years: Optional[List[int]] = None) -> str:
        """Generate cache key from essential parameters."""
        # Normalize years: sort and handle None vs []
        if years is None:
            years_normalized = []
        else:
            years_normalized = sorted(years)
        
        key_data = {
            'sector': sector,
            'folder': str(folder),
            'null_method': null_method,
            'outlier_method': outlier_method,
            'normalize_method': normalize_method,
            'years': years_normalized
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()[:12]  # Short key
    
    def _get_cache_path(self, key: str) -> Path:
        """Get cache CSV file path."""
        return self.cache_dir / f"{key}.csv"
    
    def _get_metadata_path(self, key: str) -> Path:
        """Get metadata JSON file path."""
        return self.cache_dir / f"{key}_meta.json"
    
    def has(self, sector: str, folder: str, null_method: str, 
            outlier_method: str, normalize_method: str, 
            years: Optional[List[int]] = None) -> bool:
        """Check if cache exists."""
        key = self._make_key(sector, folder, null_method, outlier_method, 
                           normalize_method, years)
        data_path = self._get_cache_path(key)
        meta_path = self._get_metadata_path(key)
        return data_path.exists() and meta_path.exists()
    
    def get(self, sector: str, folder: str = "all_data", 
            null_method: str = "skip", outlier_method: str = "iqr", 
            outlier_percentile: float = 5.0, normalize_method: str = "minmax",
            years: Optional[List[int]] = None) -> Optional[Tuple[pd.DataFrame, Optional[pd.DataFrame]]]:
        """Load preprocessed data from cache or create it if not exists."""
        key = self._make_key(sector, folder, null_method, outlier_method, 
                           normalize_method, years)
        data_path = self._get_cache_path(key)
        meta_path = self._get_metadata_path(key)
        
        # If cache exists, load it
        if data_path.exists() and meta_path.exists():
            try:
                # Load metadata
                with open(meta_path, 'r') as f:
                    metadata = json.load(f)
                
                # Load CSV data
                df = pd.read_csv(data_path)
                
                # Load outliers if exists
                outliers_df = None
                if metadata.get('outliers_file'):
                    outliers_path = self.cache_dir / metadata['outliers_file']
                    if outliers_path.exists():
                        outliers_df = pd.read_csv(outliers_path)
                
                self.logger.info(f"✅ Cache hit: {len(df)} rows, {len(df.columns)} columns")
                return df, outliers_df
                
            except Exception as e:
                self.logger.warning(f"❌ Failed to load cache: {e}")
        
        # Cache doesn't exist, create it
        self.logger.info(f"🔄 Cache miss for sector {sector}, creating new cache...")
        
        # Read raw data
        # Convert folder to full path if needed
        if folder == "all_data":
            data_dir = "data/all_data"
        else:
            data_dir = folder
        raw_df = read_sector_data(sector, data_dir)
        if raw_df is None:
            self.logger.error(f"❌ Failed to read sector data: {sector}")
            return None
        
        # Preprocess data
        try:
            df, outliers_df, scaling_params = preprocess(
                raw_df, features=None, years=years,
                null_method=null_method, outlier_method=outlier_method,
                outlier_percentile=outlier_percentile, normalize_method=normalize_method,
                save_outliers=True, save_scaling_params=True
            )
            
            # Save to cache
            self.set(df, sector, folder, null_method, outlier_method, 
                    outlier_percentile, normalize_method, years,
                    outliers_df, scaling_params)
            
            return df, outliers_df
            
        except Exception as e:
            self.logger.error(f"❌ Failed to preprocess sector {sector}: {e}")
            return None
    
    def set(self, df: pd.DataFrame, sector: str, folder: str, 
            null_method: str, outlier_method: str, outlier_percentile: float, 
            normalize_method: str, years: Optional[List[int]] = None,
            outliers_df: Optional[pd.DataFrame] = None,
            scaling_params: Optional[Dict[str, Any]] = None) -> None:
        """Save preprocessed data to cache."""
        key = self._make_key(sector, folder, null_method, outlier_method, 
                           normalize_method, years)
        data_path = self._get_cache_path(key)
        meta_path = self._get_metadata_path(key)
        
        try:
            # Save CSV data
            df.to_csv(data_path, index=False)
            
            # Save outliers if provided
            outliers_file = None
            if outliers_df is not None and not outliers_df.empty:
                outliers_file = f"{key}_outliers.csv"
                outliers_path = self.cache_dir / outliers_file
                outliers_df.to_csv(outliers_path, index=False)
                self.logger.info(f"📊 Outliers saved: {len(outliers_df)} rows to {outliers_file}")
            
            # Save scaling parameters if provided
            scaling_file = None
            if scaling_params:
                scaling_file = f"{key}_scaling_params.json"
                scaling_path = self.cache_dir / scaling_file
                with open(scaling_path, 'w') as f:
                    json.dump(scaling_params, f, indent=2)
                self.logger.info(f"⚙️ Scaling parameters saved to {scaling_file}")
            
            # Save metadata
            metadata = {
                'cache_file': data_path.name,
                'outliers_file': outliers_file,
                'scaling_params_file': scaling_file,
                'preprocessing_methods': {
                    'null_handling': null_method,
                    'outlier_handling': outlier_method,
                    'outlier_percentile': outlier_percentile,
                    'normalize_method': normalize_method
                },
                'data_info': {
                    'shape': list(df.shape),
                    'columns': list(df.columns),
                    'sector': sector,
                    'years': years,
                    'folder': str(folder)
                },
                'timestamp': datetime.now().isoformat(),
                'cache_key': key
            }
            
            with open(meta_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            self.logger.info(f"💾 Cache saved: {len(df)} rows to {data_path.name}")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to save cache: {e}")
    
    def cleanup_expired(self, max_age_hours: int = 72) -> int:
        """Clean up expired cache entries."""
        current_time = datetime.now()
        expired_count = 0
        
        for meta_file in self.cache_dir.glob("*_meta.json"):
            try:
                with open(meta_file, 'r') as f:
                    metadata = json.load(f)
                
                timestamp = datetime.fromisoformat(metadata['timestamp'])
                age_hours = (current_time - timestamp).total_seconds() / 3600
                
                if age_hours > max_age_hours:
                    # Remove both data and metadata files
                    data_file = self.cache_dir / metadata['cache_file']
                    if data_file.exists():
                        data_file.unlink()
                    meta_file.unlink()
                    expired_count += 1
                    
            except Exception:
                # Remove corrupted files
                meta_file.unlink()
                expired_count += 1
        
        if expired_count > 0:
            self.logger.info(f"🧹 Cleaned {expired_count} expired cache entries")
        
        return expired_count
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        csv_files = list(self.cache_dir.glob("*.csv"))
        total_size = sum(f.stat().st_size for f in csv_files)
        
        return {
            'entries': len(csv_files),
            'total_size_mb': round(total_size / (1024 * 1024), 2),
            'cache_dir': str(self.cache_dir)
        }
    
    def clear(self) -> None:
        """Clear all cache entries."""
        for file_path in self.cache_dir.glob("*"):
            file_path.unlink()
        self.logger.info("🧹 All cache entries cleared")