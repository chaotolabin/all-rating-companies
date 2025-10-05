"""
Simple test for refactored tiers service.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.utils.io import read_csv, write_csv
from src.core.tiering.utils.persistent_cache import PersistentCache


def test_io_utils():
    """Test I/O utilities."""
    print("TESTING I/O UTILITIES")
    print("=" * 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test data
        test_data = pd.DataFrame({
            'taxcode': ['COMP001', 'COMP002', 'COMP003'],
            'indicator1': [1.0, 2.0, 3.0],
            'indicator2': [10.0, 20.0, 30.0]
        })
        
        test_file = Path(temp_dir) / "test.csv"
        
        # Test write_csv
        print("\nTest case 1: Write CSV")
        success = write_csv(test_data, str(test_file))
        print(f"Write success: {success}")
        print(f"File exists: {test_file.exists()}")
        
        # Test read_csv
        print("\nTest case 2: Read CSV")
        loaded_data = read_csv(str(test_file))
        print(f"Loaded data shape: {loaded_data.shape if loaded_data is not None else 'None'}")
        print(f"Data matches: {test_data.equals(loaded_data) if loaded_data is not None else False}")
        
        # Test read non-existent file
        print("\nTest case 3: Read non-existent file")
        fake_file = Path(temp_dir) / "fake.csv"
        loaded_data = read_csv(str(fake_file))
        print(f"Non-existent file result: {loaded_data}")
        print(f"Expected: None")
    
    print("I/O utilities test completed!\n")


def test_persistent_cache():
    """Test PersistentCache with new requirements."""
    print("TESTING PERSISTENT CACHE")
    print("=" * 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        import os
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            # Create test data directory
            data_dir = Path("data/all_data")
            data_dir.mkdir(parents=True, exist_ok=True)
            
            # Create test sector data
            test_data = pd.DataFrame({
                'taxcode': ['COMP001', 'COMP002', 'COMP003'],
                'sector_unique_id': ['A001', 'A002', 'A003'],
                'yearreport': [2023, 2023, 2023],
                'indicator1': [1.0, 2.0, 3.0],
                'indicator2': [10.0, 20.0, 30.0]
            })
            
            # Save test data
            test_file = data_dir / "A.csv"
            test_data.to_csv(test_file, index=False)
            
            # Test PersistentCache
            cache = PersistentCache()
            
            # Test _make_key with new parameters
            print("\nTest case 1: _make_key with new parameters")
            key1 = cache._make_key("A", "all_data", "skip", "iqr", "minmax", [2023])
            key2 = cache._make_key("A", "all_data", "skip", "iqr", "minmax", [2023, 2024])
            key3 = cache._make_key("A", "all_data", "skip", "iqr", "minmax", None)
            key4 = cache._make_key("A", "all_data", "skip", "iqr", "minmax", [])
            
            print(f"Key 1 (2023): {key1}")
            print(f"Key 2 (2023,2024): {key2}")
            print(f"Key 3 (None): {key3}")
            print(f"Key 4 ([]): {key4}")
            print(f"None == []: {key3 == key4}")
            
            # Test get method (should create cache)
            print("\nTest case 2: Get method (cache miss)")
            result = cache.get("A")
            
            if result:
                df, outliers_df = result
                print(f"Cache created: {len(df)} rows, {len(df.columns)} columns")
                print(f"Outliers: {outliers_df.shape if outliers_df is not None else 'None'}")
                print(f"Columns: {list(df.columns)}")
            else:
                print("Failed to create cache")
            
            # Test get method again (should hit cache)
            print("\nTest case 3: Get method (cache hit)")
            result = cache.get("A")
            
            if result:
                df, outliers_df = result
                print(f"Cache hit: {len(df)} rows, {len(df.columns)} columns")
            else:
                print("Cache hit failed")
            
            # Test has method
            print("\nTest case 4: Has method")
            exists = cache.has("A", "all_data", "skip", "iqr", "minmax", [2023])
            print(f"Cache exists: {exists}")
            
        finally:
            os.chdir(original_cwd)
    
    print("Persistent cache test completed!\n")


if __name__ == "__main__":
    test_io_utils()
    test_persistent_cache()
