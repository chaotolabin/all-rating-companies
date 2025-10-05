"""
Test refactored tiers service with new requirements.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile
import shutil

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.services.tiers import (
    _create_synthetic_indicator, compute, load_data, 
    compute_tiers_all, compute_tiers_sector
)
from src.core.tiering.utils.io import read_csv, write_csv, read_sector_data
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
    
    print("✅ Persistent cache test completed!\n")


def test_create_synthetic_indicator():
    """Test _create_synthetic_indicator with new return format."""
    print("🚀 TESTING CREATE SYNTHETIC INDICATOR")
    print("=" * 50)
    
    # Create test data with normalized columns
    df = pd.DataFrame({
        'indicator1': [1.0, 2.0, 3.0, 4.0, 5.0],
        'indicator1_normalized': [0.0, 0.25, 0.5, 0.75, 1.0],
        'indicator2': [10.0, 20.0, 30.0, 40.0, 50.0],
        'indicator2_normalized': [0.0, 0.25, 0.5, 0.75, 1.0]
    })
    
    # Test case 1: Single indicator
    print("\n🔄 Test case 1: Single indicator")
    original, normalized, name = _create_synthetic_indicator(df, ['indicator1'])
    
    print(f"✅ Original values: {original}")
    print(f"✅ Normalized values: {normalized}")
    print(f"✅ Name: {name}")
    print(f"✅ Original matches: {np.array_equal(original, df['indicator1'].values)}")
    print(f"✅ Normalized matches: {np.array_equal(normalized, df['indicator1_normalized'].values)}")
    
    # Test case 2: Multiple indicators
    print("\n🔄 Test case 2: Multiple indicators")
    original, normalized, name = _create_synthetic_indicator(df, ['indicator1', 'indicator2'])
    
    print(f"✅ Original values: {original}")
    print(f"✅ Normalized values: {normalized}")
    print(f"✅ Name: {name}")
    
    # Calculate expected values
    expected_original = (df['indicator1'] + df['indicator2']) / 2
    expected_normalized = (df['indicator1_normalized'] + df['indicator2_normalized']) / 2
    
    print(f"✅ Original matches expected: {np.allclose(original, expected_original)}")
    print(f"✅ Normalized matches expected: {np.allclose(normalized, expected_normalized)}")
    
    # Test case 3: Multiple indicators with weights
    print("\n🔄 Test case 3: Multiple indicators with weights")
    weights = [0.7, 0.3]
    original, normalized, name = _create_synthetic_indicator(df, ['indicator1', 'indicator2'], weights)
    
    print(f"✅ Weights: {weights}")
    print(f"✅ Original values: {original}")
    print(f"✅ Normalized values: {normalized}")
    print(f"✅ Name: {name}")
    
    # Calculate expected weighted values
    expected_original = df['indicator1'] * 0.7 + df['indicator2'] * 0.3
    expected_normalized = df['indicator1_normalized'] * 0.7 + df['indicator2_normalized'] * 0.3
    
    print(f"✅ Original matches expected: {np.allclose(original, expected_original)}")
    print(f"✅ Normalized matches expected: {np.allclose(normalized, expected_normalized)}")
    
    print("✅ Create synthetic indicator test completed!\n")


def test_compute_function():
    """Test compute function with new parameters."""
    print("🚀 TESTING COMPUTE FUNCTION")
    print("=" * 50)
    
    # Create test data
    original_values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    normalized_values = np.array([0, 0.07, 0.13, 0.2, 0.27, 0.33, 0.4, 0.47, 0.53, 0.6, 0.67, 0.73, 0.8, 0.87, 0.93, 1.0])
    
    # Test case 1: High good mode
    print("\n🔄 Test case 1: High good mode")
    tier_labels, boundaries = compute(original_values, normalized_values, "TEST_INDICATOR", k=8, mode="high_good")
    
    print(f"✅ Original values: {len(original_values)}")
    print(f"✅ Normalized values: {len(normalized_values)}")
    print(f"✅ Tier labels: {tier_labels}")
    print(f"✅ Boundaries: {len(boundaries)}")
    for i, (label, boundary) in enumerate(zip(tier_labels, boundaries)):
        print(f"   {label}: {boundary}")
    
    # Test case 2: Low good mode
    print("\n🔄 Test case 2: Low good mode")
    tier_labels, boundaries = compute(original_values, normalized_values, "TEST_INDICATOR", k=8, mode="low_good")
    
    print(f"✅ Tier labels: {tier_labels}")
    print(f"✅ Boundaries: {len(boundaries)}")
    for i, (label, boundary) in enumerate(zip(tier_labels, boundaries)):
        print(f"   {label}: {boundary}")
    
    # Test case 3: Empty data
    print("\n🔄 Test case 3: Empty data")
    empty_original = np.array([])
    empty_normalized = np.array([])
    tier_labels, boundaries = compute(empty_original, empty_normalized, "TEST_INDICATOR")
    
    print(f"✅ Empty data tier labels: {tier_labels}")
    print(f"✅ Empty data boundaries: {len(boundaries)}")
    
    print("✅ Compute function test completed!\n")


def test_load_data_mock():
    """Test load_data with mock PersistentCache."""
    print("🚀 TESTING LOAD DATA (MOCK)")
    print("=" * 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        import os
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        
        try:
            # Create mock data directory
            data_dir = Path("data/all_data")
            data_dir.mkdir(parents=True, exist_ok=True)
            
            # Create test sector data
            test_data = pd.DataFrame({
                'taxcode': ['COMP001', 'COMP002', 'COMP003'],
                'sector_unique_id': ['A001', 'A002', 'A003'],
                'yearreport': [2023, 2023, 2023],
                'cluster_label': [0, 1, 0],
                'indicator1': [1.0, 2.0, 3.0],
                'indicator1_normalized': [0.0, 0.5, 1.0],
                'indicator2': [10.0, 20.0, 30.0],
                'indicator2_normalized': [0.0, 0.5, 1.0]
            })
            
            # Save test data
            test_file = data_dir / "A.csv"
            test_data.to_csv(test_file, index=False)
            
            # Test load_data for specific sector
            print("\n🔄 Test case 1: Load specific sector")
            df, outliers_df = load_data(sector="A", indicators=['indicator1', 'indicator2'])
            
            print(f"✅ Sector: A")
            print(f"✅ Data shape: {df.shape}")
            print(f"✅ Outliers shape: {outliers_df.shape if outliers_df is not None else 'None'}")
            print(f"✅ Columns: {list(df.columns)}")
            
            # Test load_data with cluster filter
            print("\n🔄 Test case 2: Load with cluster filter")
            df, outliers_df = load_data(sector="A", cluster_label=0, indicators=['indicator1'])
            
            print(f"✅ Sector: A, Cluster: 0")
            print(f"✅ Data shape: {df.shape}")
            print(f"✅ Cluster labels: {df['cluster_label'].unique() if 'cluster_label' in df.columns else 'N/A'}")
            print(f"✅ Columns: {list(df.columns)}")
            
            # Test load_data for all sectors
            print("\n🔄 Test case 3: Load all sectors")
            df, outliers_df = load_data(indicators=['indicator1'])
            
            print(f"✅ All sectors")
            print(f"✅ Data shape: {df.shape}")
            print(f"✅ Outliers shape: {outliers_df.shape if outliers_df is not None else 'None'}")
            print(f"✅ Columns: {list(df.columns)}")
            
        finally:
            os.chdir(original_cwd)
    
    print("✅ Load data test completed!\n")


if __name__ == "__main__":
    test_io_utils()
    test_persistent_cache()
    test_create_synthetic_indicator()
    test_compute_function()
    test_load_data_mock()
