"""
Test functional persistent cache.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile
import json
import time

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.services.persistent_cache import (
    save_preprocessed_data, load_preprocessed_data, has_preprocessed_data,
    cleanup_expired_cache, get_cache_stats
)


def test_save_preprocessed_data():
    """Test saving preprocessed data."""
    print("🚀 TESTING SAVE PREPROCESSED DATA")
    print("=" * 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Change to temp directory
        import os
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            # Create test data
            df = pd.DataFrame({
                'taxcode': ['COMP001', 'COMP002', 'COMP003'],
                'sector_unique_id': ['G001', 'G002', 'G003'],
                'yearreport': [2023, 2023, 2023],
                'indicator1': [1.0, 2.0, 3.0],
                'indicator2': [10.0, 20.0, 30.0]
            })
            
            outliers_df = pd.DataFrame({
                'taxcode': ['COMP004'],
                'sector_unique_id': ['G004'],
                'yearreport': [2023],
                'indicator1': [100.0],
                'indicator2': [1000.0]
            })
            
            scaling_params = {
                'indicator1': {
                    'method': 'minmax',
                    'min': 1.0,
                    'max': 3.0
                },
                'indicator2': {
                    'method': 'std',
                    'mean': 20.0,
                    'std': 10.0
                }
            }
            
            # Test case 1: Save with all data
            print("\n🔄 Test case 1: Save with all data")
            folder = "test_folder"
            features = ['indicator1', 'indicator2']
            years = [2023]
            null_method = "skip"
            outlier_method = "iqr"
            outlier_percentile = 5.0
            normalize_method = "minmax"
            
            cache_key = save_preprocessed_data(
                df, folder, features, years, null_method,
                outlier_method, outlier_percentile, normalize_method,
                outliers_df, scaling_params
            )
            
            print(f"✅ Cache key: {cache_key}")
            print(f"✅ Data shape: {df.shape}")
            print(f"✅ Outliers shape: {outliers_df.shape}")
            print(f"✅ Scaling params: {len(scaling_params)} features")
            
            # Check files were created
            cache_dir = Path("cache/preprocessed")
            data_file = cache_dir / f"{cache_key}.csv"
            outliers_file = cache_dir / f"{cache_key}_outliers.csv"
            scaling_file = cache_dir / f"{cache_key}_scaling_params.json"
            meta_file = cache_dir / f"{cache_key}_meta.json"
            
            print(f"✅ Data file exists: {data_file.exists()}")
            print(f"✅ Outliers file exists: {outliers_file.exists()}")
            print(f"✅ Scaling file exists: {scaling_file.exists()}")
            print(f"✅ Metadata file exists: {meta_file.exists()}")
            
            # Test case 2: Save without outliers and scaling
            print("\n🔄 Test case 2: Save without outliers and scaling")
            cache_key2 = save_preprocessed_data(
                df, folder, features, years, null_method,
                outlier_method, outlier_percentile, normalize_method
            )
            
            print(f"✅ Cache key 2: {cache_key2}")
            print(f"✅ Different keys: {cache_key != cache_key2}")
            
            # Test case 3: Save with different parameters
            print("\n🔄 Test case 3: Save with different parameters")
            cache_key3 = save_preprocessed_data(
                df, folder, features, [2022, 2023], "median",
                "percentile", 10.0, "std"
            )
            
            print(f"✅ Cache key 3: {cache_key3}")
            print(f"✅ Different from key 1: {cache_key != cache_key3}")
            print(f"✅ Different from key 2: {cache_key2 != cache_key3}")
            
        finally:
            os.chdir(original_cwd)
    
    print("✅ Save preprocessed data test completed!\n")


def test_load_preprocessed_data():
    """Test loading preprocessed data."""
    print("🚀 TESTING LOAD PREPROCESSED DATA")
    print("=" * 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        import os
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            # Create test data and save it
            df = pd.DataFrame({
                'taxcode': ['COMP001', 'COMP002', 'COMP003'],
                'sector_unique_id': ['G001', 'G002', 'G003'],
                'yearreport': [2023, 2023, 2023],
                'indicator1': [1.0, 2.0, 3.0],
                'indicator2': [10.0, 20.0, 30.0]
            })
            
            outliers_df = pd.DataFrame({
                'taxcode': ['COMP004'],
                'sector_unique_id': ['G004'],
                'yearreport': [2023],
                'indicator1': [100.0],
                'indicator2': [1000.0]
            })
            
            scaling_params = {
                'indicator1': {
                    'method': 'minmax',
                    'min': 1.0,
                    'max': 3.0
                }
            }
            
            # Save data
            cache_key = save_preprocessed_data(
                df, "test_folder", ['indicator1', 'indicator2'], [2023],
                "skip", "iqr", 5.0, "minmax", outliers_df, scaling_params
            )
            
            # Test case 1: Load existing data
            print("\n🔄 Test case 1: Load existing data")
            result = load_preprocessed_data(cache_key)
            
            if result:
                loaded_df, loaded_outliers, loaded_scaling = result
                print(f"✅ Cache key: {cache_key}")
                print(f"✅ Loaded data shape: {loaded_df.shape}")
                print(f"✅ Loaded outliers shape: {loaded_outliers.shape if loaded_outliers is not None else 'None'}")
                print(f"✅ Loaded scaling params: {len(loaded_scaling) if loaded_scaling else 0}")
                
                # Verify data integrity
                print(f"✅ Data matches: {df.equals(loaded_df)}")
                if loaded_outliers is not None:
                    print(f"✅ Outliers match: {outliers_df.equals(loaded_outliers)}")
                if loaded_scaling:
                    print(f"✅ Scaling match: {scaling_params == loaded_scaling}")
            else:
                print("❌ Failed to load data")
            
            # Test case 2: Load non-existent data
            print("\n🔄 Test case 2: Load non-existent data")
            fake_key = "fake_cache_key_12345"
            result = load_preprocessed_data(fake_key)
            
            print(f"✅ Fake cache key: {fake_key}")
            print(f"✅ Result: {result}")
            print(f"✅ Expected: None")
            
            # Test case 3: Load with corrupted metadata
            print("\n🔄 Test case 3: Load with corrupted metadata")
            cache_dir = Path("cache/preprocessed")
            meta_file = cache_dir / f"{cache_key}_meta.json"
            
            # Corrupt the metadata file
            with open(meta_file, 'w') as f:
                f.write("invalid json content")
            
            result = load_preprocessed_data(cache_key)
            print(f"✅ Corrupted metadata result: {result}")
            print(f"✅ Expected: None (due to corruption)")
            
        finally:
            os.chdir(original_cwd)
    
    print("✅ Load preprocessed data test completed!\n")


def test_has_preprocessed_data():
    """Test checking if preprocessed data exists."""
    print("🚀 TESTING HAS PREPROCESSED DATA")
    print("=" * 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        import os
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            # Create and save test data
            df = pd.DataFrame({
                'indicator1': [1.0, 2.0, 3.0],
                'indicator2': [10.0, 20.0, 30.0]
            })
            
            cache_key = save_preprocessed_data(
                df, "test_folder", ['indicator1', 'indicator2'], [2023],
                "skip", "iqr", 5.0, "minmax"
            )
            
            # Test case 1: Check existing data
            print("\n🔄 Test case 1: Check existing data")
            exists = has_preprocessed_data(
                "test_folder", ['indicator1', 'indicator2'], [2023],
                "skip", "iqr", 5.0, "minmax"
            )
            
            print(f"✅ Parameters: test_folder, [indicator1, indicator2], [2023], skip, iqr, 5.0, minmax")
            print(f"✅ Exists: {exists}")
            print(f"✅ Expected: True")
            
            # Test case 2: Check with different parameters
            print("\n🔄 Test case 2: Check with different parameters")
            exists = has_preprocessed_data(
                "test_folder", ['indicator1', 'indicator2'], [2022],  # Different year
                "skip", "iqr", 5.0, "minmax"
            )
            
            print(f"✅ Parameters: test_folder, [indicator1, indicator2], [2022], skip, iqr, 5.0, minmax")
            print(f"✅ Exists: {exists}")
            print(f"✅ Expected: False (different year)")
            
            # Test case 3: Check with different features
            print("\n🔄 Test case 3: Check with different features")
            exists = has_preprocessed_data(
                "test_folder", ['indicator1'], [2023],  # Different features
                "skip", "iqr", 5.0, "minmax"
            )
            
            print(f"✅ Parameters: test_folder, [indicator1], [2023], skip, iqr, 5.0, minmax")
            print(f"✅ Exists: {exists}")
            print(f"✅ Expected: False (different features)")
            
            # Test case 4: Check with different folder
            print("\n🔄 Test case 4: Check with different folder")
            exists = has_preprocessed_data(
                "different_folder", ['indicator1', 'indicator2'], [2023],
                "skip", "iqr", 5.0, "minmax"
            )
            
            print(f"✅ Parameters: different_folder, [indicator1, indicator2], [2023], skip, iqr, 5.0, minmax")
            print(f"✅ Exists: {exists}")
            print(f"✅ Expected: False (different folder)")
            
        finally:
            os.chdir(original_cwd)
    
    print("✅ Has preprocessed data test completed!\n")


def test_cleanup_expired_cache():
    """Test cache cleanup functionality."""
    print("🚀 TESTING CLEANUP EXPIRED CACHE")
    print("=" * 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        import os
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            # Create test data
            df = pd.DataFrame({
                'indicator1': [1.0, 2.0, 3.0],
                'indicator2': [10.0, 20.0, 30.0]
            })
            
            # Save data
            cache_key = save_preprocessed_data(
                df, "test_folder", ['indicator1', 'indicator2'], [2023],
                "skip", "iqr", 5.0, "minmax"
            )
            
            # Test case 1: Cleanup with very short max age (should clean everything)
            print("\n🔄 Test case 1: Cleanup with very short max age")
            cleaned_count = cleanup_expired_cache(max_age_hours=0.001)  # ~3.6 seconds
            
            print(f"✅ Max age: 0.001 hours (~3.6 seconds)")
            print(f"✅ Cleaned files: {cleaned_count}")
            print(f"✅ Expected: > 0 (should clean recent files)")
            
            # Check if files were actually cleaned
            cache_dir = Path("cache/preprocessed")
            remaining_files = list(cache_dir.glob("*"))
            print(f"✅ Remaining files: {len(remaining_files)}")
            
            # Test case 2: Cleanup with very long max age (should clean nothing)
            print("\n🔄 Test case 2: Cleanup with very long max age")
            
            # Save data again
            cache_key2 = save_preprocessed_data(
                df, "test_folder2", ['indicator1'], [2023],
                "skip", "iqr", 5.0, "minmax"
            )
            
            cleaned_count = cleanup_expired_cache(max_age_hours=24*365)  # 1 year
            
            print(f"✅ Max age: 24*365 hours (1 year)")
            print(f"✅ Cleaned files: {cleaned_count}")
            print(f"✅ Expected: 0 (should not clean recent files)")
            
            # Test case 3: Cleanup with no cache directory
            print("\n🔄 Test case 3: Cleanup with no cache directory")
            import shutil
            shutil.rmtree("cache")
            
            cleaned_count = cleanup_expired_cache()
            
            print(f"✅ No cache directory")
            print(f"✅ Cleaned files: {cleaned_count}")
            print(f"✅ Expected: 0 (no files to clean)")
            
        finally:
            os.chdir(original_cwd)
    
    print("✅ Cleanup expired cache test completed!\n")


def test_get_cache_stats():
    """Test cache statistics."""
    print("🚀 TESTING GET CACHE STATS")
    print("=" * 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        import os
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            # Test case 1: Empty cache
            print("\n🔄 Test case 1: Empty cache")
            stats = get_cache_stats()
            
            print(f"✅ Stats: {stats}")
            print(f"✅ Total files: {stats['total_files']}")
            print(f"✅ Total size: {stats['total_size_mb']} MB")
            print(f"✅ Entries: {stats['entries']}")
            print(f"✅ Expected: all zeros")
            
            # Test case 2: Cache with data
            print("\n🔄 Test case 2: Cache with data")
            
            # Create and save test data
            df1 = pd.DataFrame({
                'indicator1': [1.0, 2.0, 3.0],
                'indicator2': [10.0, 20.0, 30.0]
            })
            
            df2 = pd.DataFrame({
                'indicator3': [100.0, 200.0, 300.0]
            })
            
            cache_key1 = save_preprocessed_data(
                df1, "test_folder1", ['indicator1', 'indicator2'], [2023],
                "skip", "iqr", 5.0, "minmax"
            )
            
            cache_key2 = save_preprocessed_data(
                df2, "test_folder2", ['indicator3'], [2023],
                "median", "percentile", 10.0, "std"
            )
            
            stats = get_cache_stats()
            
            print(f"✅ Stats: {stats}")
            print(f"✅ Total files: {stats['total_files']}")
            print(f"✅ Total size: {stats['total_size_mb']} MB")
            print(f"✅ Entries: {stats['entries']}")
            print(f"✅ Expected: > 0 for all values")
            
            # Test case 3: Cache with corrupted metadata
            print("\n🔄 Test case 3: Cache with corrupted metadata")
            
            # Corrupt one metadata file
            cache_dir = Path("cache/preprocessed")
            meta_files = list(cache_dir.glob("*_meta.json"))
            if meta_files:
                with open(meta_files[0], 'w') as f:
                    f.write("invalid json")
                
                stats = get_cache_stats()
                
                print(f"✅ Stats with corruption: {stats}")
                print(f"✅ Should still work (corrupted files ignored)")
            
        finally:
            os.chdir(original_cwd)
    
    print("✅ Get cache stats test completed!\n")


if __name__ == "__main__":
    test_save_preprocessed_data()
    test_load_preprocessed_data()
    test_has_preprocessed_data()
    test_cleanup_expired_cache()
    test_get_cache_stats()
