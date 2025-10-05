"""
Test persistent cache functionality with console output for verification.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
from src.core.tiering.utils.persistent_cache import PersistentCache


def test_persistent_cache_basic():
    """Test basic persistent cache functionality."""
    print("\n=== TESTING Persistent Cache Basic ===")
    
    # Create temporary directory for testing
    temp_dir = tempfile.mkdtemp()
    cache = PersistentCache(cache_dir=temp_dir)
    
    try:
        # Create test data
        df = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [10, 20, 30, 40, 50],
            'yearreport': [2021, 2021, 2022, 2022, 2023]
        })
        
        print("Test DataFrame:")
        print(df)
        print(f"Shape: {df.shape}")
        
        # Test parameters
        folder = "test_folder"
        features = ['feature1', 'feature2']
        years = [2021, 2022]
        null_method = "skip"
        outlier_method = "iqr"
        outlier_percentile = 5.0
        normalize_enable = True
        
        # Test cache miss (should return None)
        cached_data = cache.get(folder, features, years, null_method, 
                               outlier_method, outlier_percentile, normalize_enable)
        print(f"\nCache miss result: {cached_data is None}")
        
        # Test cache set
        cache.set(df, folder, features, years, null_method, 
                 outlier_method, outlier_percentile, normalize_enable)
        print("✅ Data saved to cache")
        
        # Test cache hit
        cached_data = cache.get(folder, features, years, null_method, 
                               outlier_method, outlier_percentile, normalize_enable)
        print(f"\nCache hit result:")
        print(cached_data)
        print(f"Shape: {cached_data.shape}")
        
        # Verify data integrity
        assert cached_data is not None
        assert cached_data.shape == df.shape
        assert cached_data.equals(df)
        print("✅ Data integrity verified!")
        
        # Test cache stats
        stats = cache.get_stats()
        print(f"\nCache stats: {stats}")
        assert stats['entries'] == 1
        assert stats['total_size_mb'] > 0
        
    finally:
        # Cleanup
        shutil.rmtree(temp_dir)
        print("✅ Cleanup completed")


def test_persistent_cache_different_params():
    """Test cache with different parameters."""
    print("\n=== TESTING Persistent Cache Different Params ===")
    
    temp_dir = tempfile.mkdtemp()
    cache = PersistentCache(cache_dir=temp_dir)
    
    try:
        df1 = pd.DataFrame({'feature1': [1, 2, 3]})
        df2 = pd.DataFrame({'feature2': [10, 20, 30]})
        
        # Save with different parameters
        cache.set(df1, "folder1", ['feature1'], [2021], "skip", "iqr", 5.0, True)
        cache.set(df2, "folder2", ['feature2'], [2022], "median", "percentile", 10.0, False)
        
        print("Saved 2 different datasets with different parameters")
        
        # Test retrieval
        result1 = cache.get("folder1", ['feature1'], [2021], "skip", "iqr", 5.0, True)
        result2 = cache.get("folder2", ['feature2'], [2022], "median", "percentile", 10.0, False)
        
        print(f"Retrieved dataset 1: {result1.shape}")
        print(f"Retrieved dataset 2: {result2.shape}")
        
        assert result1 is not None and result1.equals(df1)
        assert result2 is not None and result2.equals(df2)
        
        # Test wrong parameters (should return None)
        wrong_result = cache.get("folder1", ['feature1'], [2022], "skip", "iqr", 5.0, True)
        assert wrong_result is None
        
        print("✅ Different parameters test passed!")
        
    finally:
        shutil.rmtree(temp_dir)


def test_persistent_cache_cleanup():
    """Test cache cleanup functionality."""
    print("\n=== TESTING Persistent Cache Cleanup ===")
    
    temp_dir = tempfile.mkdtemp()
    cache = PersistentCache(cache_dir=temp_dir)
    
    try:
        # Create some test data
        df = pd.DataFrame({'feature1': [1, 2, 3]})
        
        # Save data
        cache.set(df, "test_folder", ['feature1'], [2021], "skip", "iqr", 5.0, True)
        
        # Verify it exists
        assert cache.has("test_folder", ['feature1'], [2021], "skip", "iqr", 5.0, True)
        
        # Test cleanup
        cleaned = cache.cleanup_expired(max_age_hours=0)  # Clean everything
        print(f"Cleaned {cleaned} expired entries")
        
        # Verify it's gone
        assert not cache.has("test_folder", ['feature1'], [2021], "skip", "iqr", 5.0, True)
        
        print("✅ Cleanup test passed!")
        
    finally:
        shutil.rmtree(temp_dir)


def test_persistent_cache_clear():
    """Test cache clear functionality."""
    print("\n=== TESTING Persistent Cache Clear ===")
    
    temp_dir = tempfile.mkdtemp()
    cache = PersistentCache(cache_dir=temp_dir)
    
    try:
        # Create multiple test datasets
        for i in range(3):
            df = pd.DataFrame({'feature': [i, i+1, i+2]})
            cache.set(df, f"folder{i}", ['feature'], [2021], "skip", "iqr", 5.0, True)
        
        # Verify they exist
        stats_before = cache.get_stats()
        print(f"Entries before clear: {stats_before['entries']}")
        assert stats_before['entries'] == 3
        
        # Clear cache
        cache.clear()
        
        # Verify they're gone
        stats_after = cache.get_stats()
        print(f"Entries after clear: {stats_after['entries']}")
        assert stats_after['entries'] == 0
        
        print("✅ Clear test passed!")
        
    finally:
        shutil.rmtree(temp_dir)


def test_persistent_cache_integration():
    """Test persistent cache integration with preprocessing."""
    print("\n=== TESTING Persistent Cache Integration ===")
    
    temp_dir = tempfile.mkdtemp()
    cache = PersistentCache(cache_dir=temp_dir)
    
    try:
        # Create test data
        df = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5, 100],  # 100 is outlier
            'feature2': [10, 20, 30, 40, 50, 60],
            'yearreport': [2021, 2021, 2022, 2022, 2023, 2023]
        })
        
        print("Original data:")
        print(df)
        print(f"Feature1 range: {df['feature1'].min()} - {df['feature1'].max()}")
        
        # Simulate preprocessing
        from src.core.tiering.utils.preprocess import preprocess
        
        # First run - should preprocess and cache
        print("\n--- First run (preprocess + cache) ---")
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
        print(f"Feature1 range: {result1['feature1'].min()} - {result1['feature1'].max()}")
        print(f"Has normalized columns: {any('_normalized' in col for col in result1.columns)}")
        
        # Save to cache
        cache.set(result1, "test_folder", ['feature1', 'feature2'], [2021, 2022, 2023], 
                 "skip", "iqr", 5.0, True)
        
        # Second run - should load from cache
        print("\n--- Second run (load from cache) ---")
        cached_result = cache.get("test_folder", ['feature1', 'feature2'], [2021, 2022, 2023], 
                                 "skip", "iqr", 5.0, True)
        
        print("Cached result:")
        print(cached_result)
        print(f"Feature1 range: {cached_result['feature1'].min()} - {cached_result['feature1'].max()}")
        
        # Verify results are identical
        assert cached_result is not None
        assert cached_result.equals(result1)
        print("✅ Integration test passed!")
        
    finally:
        shutil.rmtree(temp_dir)


def run_all_cache_tests():
    """Run all persistent cache tests."""
    print("🚀 STARTING PERSISTENT CACHE TESTS")
    print("=" * 50)
    
    try:
        test_persistent_cache_basic()
        test_persistent_cache_different_params()
        test_persistent_cache_cleanup()
        test_persistent_cache_clear()
        test_persistent_cache_integration()
        
        print("\n" + "=" * 50)
        print("🎉 ALL PERSISTENT CACHE TESTS PASSED!")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        raise


if __name__ == "__main__":
    run_all_cache_tests()
