"""
Test new simplified persistent cache with CSV format.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.utils.persistent_cache import PersistentCache
from src.core.tiering.utils.preprocess import preprocess


def test_new_cache():
    """Test new simplified persistent cache."""
    print("🚀 TESTING NEW SIMPLIFIED CACHE")
    print("=" * 50)
    
    # Create test data
    df = pd.DataFrame({
        'feature1': [1, 2, 3, 4, 5, 100],  # With outlier
        'feature2': [10, 20, 30, 40, 50, 60],
        'yearreport': [2021, 2021, 2022, 2022, 2023, 2023]
    })
    
    print("📊 Original data:")
    print(df)
    print(f"Shape: {df.shape}")
    print(f"Feature1 range: {df['feature1'].min()} - {df['feature1'].max()}")
    
    # Test cache
    cache = PersistentCache()
    
    # Test 1: Cache miss - preprocess and save
    print("\n🔄 Test 1: Cache miss (preprocess + save)")
    result1 = preprocess(
        df=df,
        features=['feature1', 'feature2'],
        years=[2021, 2022, 2023],
        null_method="skip",
        outlier_method="iqr",
        outlier_percentile=5.0,
        normalize_method="minmax"
    )
    
    print("Preprocessed result:")
    print(result1)
    print(f"Shape: {result1.shape}")
    print(f"Columns: {list(result1.columns)}")
    print(f"Feature1 range: {result1['feature1'].min()} - {result1['feature1'].max()}")
    
    # Save to cache
    cache.set(
        df=result1,
        folder="test_folder",
        features=['feature1', 'feature2'],
        years=[2021, 2022, 2023],
        null_method="skip",
        outlier_method="iqr",
        outlier_percentile=5.0,
        normalize_method="minmax"
    )
    
    # Test 2: Cache hit - load from cache
    print("\n✅ Test 2: Cache hit (load from cache)")
    cached_data = cache.get(
        folder="test_folder",
        features=['feature1', 'feature2'],
        years=[2021, 2022, 2023],
        null_method="skip",
        outlier_method="iqr",
        outlier_percentile=5.0,
        normalize_method="minmax"
    )
    
    if cached_data is not None:
        print("Cached data loaded:")
        print(cached_data)
        print(f"Shape: {cached_data.shape}")
        print(f"Columns: {list(cached_data.columns)}")
        print("✅ Cache hit successful!")
    else:
        print("❌ Cache hit failed!")
    
    # Test 3: Check cache files
    print("\n📁 Test 3: Check cache files")
    cache_dir = cache.cache_dir
    print(f"Cache directory: {cache_dir}")
    
    csv_files = list(cache_dir.glob("*.csv"))
    json_files = list(cache_dir.glob("*_meta.json"))
    
    print(f"CSV files: {[f.name for f in csv_files]}")
    print(f"JSON metadata files: {[f.name for f in json_files]}")
    
    # Check metadata content
    if json_files:
        with open(json_files[0], 'r') as f:
            import json
            metadata = json.load(f)
            print("\n📋 Metadata content:")
            print(json.dumps(metadata, indent=2))
    
    # Test 4: Cache statistics
    print("\n📊 Test 4: Cache statistics")
    stats = cache.get_stats()
    print(f"Cache stats: {stats}")
    
    print("\n🎉 ALL CACHE TESTS COMPLETED!")


if __name__ == "__main__":
    test_new_cache()
