"""
Test lazy loading with TiersService using new cache.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.services.tiers import compute_all, compute_sector
from src.core.tiering.utils.persistent_cache import PersistentCache


def test_lazy_loading():
    """Test lazy loading with TiersService."""
    print("🚀 TESTING LAZY LOADING WITH TIERS SERVICE")
    print("=" * 60)
    
    # Create test data folder structure
    test_folder = Path("data/test_cache")
    test_folder.mkdir(parents=True, exist_ok=True)
    
    # Create test CSV files
    df1 = pd.DataFrame({
        'taxcode': ['A001', 'A002', 'A003', 'A004', 'A005'],
        'sector_unique_id': ['G', 'G', 'G', 'G', 'G'],
        'STD_RTD97': [1, 2, 3, 4, 5],
        'STD_RTD71': [10, 20, 30, 40, 50],
        'yearreport': [2021, 2021, 2022, 2022, 2023]
    })
    
    df2 = pd.DataFrame({
        'taxcode': ['B001', 'B002', 'B003', 'B004', 'B005'],
        'sector_unique_id': ['F', 'F', 'F', 'F', 'F'],
        'STD_RTD97': [2, 4, 6, 8, 10],
        'STD_RTD71': [20, 40, 60, 80, 100],
        'yearreport': [2021, 2021, 2022, 2022, 2023]
    })
    
    # Save test data
    df1.to_csv(test_folder / "G.csv", index=False)
    df2.to_csv(test_folder / "F.csv", index=False)
    
    print("📊 Test data created:")
    print(f"G sector: {len(df1)} rows")
    print(f"F sector: {len(df2)} rows")
    
    # Test 1: First call - should preprocess and cache
    print("\n🔄 Test 1: First call (preprocess + cache)")
    result1 = compute_all(
        folder=str(test_folder),
        spec="STD_RTD97",
        k=3,
        write=False
    )
    
    print("Result 1:")
    print(f"Indicator: {result1['indicator']}")
    print(f"Tiers: {len(result1['tiers'])}")
    for tier in result1['tiers']:
        print(f"  Tier {tier['tier']}: count={tier['count']}, range={tier['range']}")
    
    # Test 2: Second call - should use cache
    print("\n✅ Test 2: Second call (cache hit)")
    result2 = compute_all(
        folder=str(test_folder),
        spec="STD_RTD97",
        k=3,
        write=False
    )
    
    print("Result 2:")
    print(f"Indicator: {result2['indicator']}")
    print(f"Tiers: {len(result2['tiers'])}")
    for tier in result2['tiers']:
        print(f"  Tier {tier['tier']}: count={tier['count']}, range={tier['range']}")
    
    # Test 3: Different parameters - should create new cache
    print("\n🔄 Test 3: Different parameters (new cache)")
    result3 = compute_all(
        folder=str(test_folder),
        spec="STD_RTD97",  # Use same feature but different k
        k=4,
        write=False
    )
    
    print("Result 3:")
    print(f"Indicator: {result3['indicator']}")
    print(f"Tiers: {len(result3['tiers'])}")
    for tier in result3['tiers']:
        print(f"  Tier {tier['tier']}: count={tier['count']}, range={tier['range']}")
    
    # Test 4: Check cache files
    print("\n📁 Test 4: Check cache files")
    cache = PersistentCache()
    cache_dir = cache.cache_dir
    
    csv_files = list(cache_dir.glob("*.csv"))
    json_files = list(cache_dir.glob("*_meta.json"))
    
    print(f"Cache directory: {cache_dir}")
    print(f"CSV files: {len(csv_files)}")
    print(f"JSON files: {len(json_files)}")
    
    for csv_file in csv_files:
        print(f"  📄 {csv_file.name}")
        df = pd.read_csv(csv_file)
        print(f"    Shape: {df.shape}")
        print(f"    Columns: {list(df.columns)}")
    
    # Test 5: Cache statistics
    print("\n📊 Test 5: Cache statistics")
    stats = cache.get_stats()
    print(f"Cache stats: {stats}")
    
    # Cleanup
    import shutil
    shutil.rmtree(test_folder)
    print(f"\n🧹 Cleaned up test folder: {test_folder}")
    
    print("\n🎉 ALL LAZY LOADING TESTS COMPLETED!")


if __name__ == "__main__":
    test_lazy_loading()
