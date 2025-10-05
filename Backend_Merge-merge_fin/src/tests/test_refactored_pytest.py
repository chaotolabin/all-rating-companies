"""
Pytest tests for refactored tiers service with input/output logging.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile
import pytest

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.utils.io import read_csv, write_csv, read_sector_data
from src.core.tiering.utils.persistent_cache import PersistentCache
from src.core.tiering.services.tiers import (
    _create_synthetic_indicator, compute, load_data, 
    compute_tiers_all, compute_tiers_sector
)


class TestIOUtils:
    """Test I/O utilities with input/output logging."""
    
    def test_write_read_csv(self, capsys):
        """Test CSV write and read operations."""
        print("\n=== TEST: Write and Read CSV ===")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Input data
            test_data = pd.DataFrame({
                'taxcode': ['COMP001', 'COMP002', 'COMP003'],
                'indicator1': [1.0, 2.0, 3.0],
                'indicator2': [10.0, 20.0, 30.0]
            })
            
            test_file = Path(temp_dir) / "test.csv"
            
            print(f"INPUT - Test data shape: {test_data.shape}")
            print(f"INPUT - Test data columns: {list(test_data.columns)}")
            print(f"INPUT - Test data:\n{test_data}")
            
            # Test write_csv
            print("\n--- Testing write_csv ---")
            success = write_csv(test_data, str(test_file))
            
            print(f"OUTPUT - Write success: {success}")
            print(f"OUTPUT - File exists: {test_file.exists()}")
            
            # Test read_csv
            print("\n--- Testing read_csv ---")
            loaded_data = read_csv(str(test_file))
            
            print(f"OUTPUT - Loaded data shape: {loaded_data.shape if loaded_data is not None else 'None'}")
            print(f"OUTPUT - Loaded data:\n{loaded_data}")
            print(f"OUTPUT - Data matches: {test_data.equals(loaded_data) if loaded_data is not None else False}")
            
            # Assertions
            assert success == True
            assert test_file.exists()
            assert loaded_data is not None
            assert test_data.equals(loaded_data)
    
    def test_read_nonexistent_file(self, capsys):
        """Test reading non-existent file."""
        print("\n=== TEST: Read Non-existent File ===")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            fake_file = Path(temp_dir) / "fake.csv"
            
            print(f"INPUT - Fake file path: {fake_file}")
            print(f"INPUT - File exists: {fake_file.exists()}")
            
            loaded_data = read_csv(str(fake_file))
            
            print(f"OUTPUT - Loaded data: {loaded_data}")
            print(f"OUTPUT - Expected: None")
            
            # Assertions
            assert loaded_data is None


class TestPersistentCache:
    """Test PersistentCache with input/output logging."""
    
    def test_make_key(self, capsys):
        """Test _make_key method."""
        print("\n=== TEST: _make_key Method ===")
        
        cache = PersistentCache()
        
        # Test cases
        test_cases = [
            ("A", "all_data", "skip", "iqr", "minmax", [2023], "Single year"),
            ("A", "all_data", "skip", "iqr", "minmax", [2023, 2024], "Multiple years"),
            ("A", "all_data", "skip", "iqr", "minmax", None, "None years"),
            ("A", "all_data", "skip", "iqr", "minmax", [], "Empty years"),
            ("B", "all_data", "skip", "iqr", "minmax", [2023], "Different sector"),
        ]
        
        keys = []
        for i, (sector, folder, null_method, outlier_method, normalize_method, years, description) in enumerate(test_cases):
            print(f"\n--- Test case {i+1}: {description} ---")
            print(f"INPUT - sector: {sector}")
            print(f"INPUT - folder: {folder}")
            print(f"INPUT - null_method: {null_method}")
            print(f"INPUT - outlier_method: {outlier_method}")
            print(f"INPUT - normalize_method: {normalize_method}")
            print(f"INPUT - years: {years}")
            
            key = cache._make_key(sector, folder, null_method, outlier_method, normalize_method, years)
            keys.append(key)
            
            print(f"OUTPUT - Generated key: {key}")
        
        # Test None == [] equivalence
        print(f"\n--- Testing None == [] equivalence ---")
        print(f"OUTPUT - None == []: {keys[2] == keys[3]}")
        
        # Assertions
        assert len(set(keys)) == 4  # Should have 4 unique keys (None and [] are same)
        assert keys[2] == keys[3]  # None should equal []
        assert keys[0] != keys[4]  # Different sectors should have different keys
    
    def test_cache_creation_with_mock_data(self, capsys):
        """Test cache creation with mock data."""
        print("\n=== TEST: Cache Creation with Mock Data ===")
        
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
                
                print(f"INPUT - Created test data shape: {test_data.shape}")
                print(f"INPUT - Test data:\n{test_data}")
                print(f"INPUT - Test file path: {test_file}")
                print(f"INPUT - Test file exists: {test_file.exists()}")
                
                # Test PersistentCache
                cache = PersistentCache()
                
                print(f"\n--- Testing cache.get() (cache miss) ---")
                result = cache.get("A")
                
                if result:
                    df, outliers_df = result
                    print(f"OUTPUT - Cache created successfully")
                    print(f"OUTPUT - Main data shape: {df.shape}")
                    print(f"OUTPUT - Main data columns: {list(df.columns)}")
                    print(f"OUTPUT - Outliers shape: {outliers_df.shape if outliers_df is not None else 'None'}")
                    print(f"OUTPUT - Main data sample:\n{df.head()}")
                    
                    # Test cache hit
                    print(f"\n--- Testing cache.get() (cache hit) ---")
                    result2 = cache.get("A")
                    
                    if result2:
                        df2, outliers_df2 = result2
                        print(f"OUTPUT - Cache hit successful")
                        print(f"OUTPUT - Main data shape: {df2.shape}")
                        print(f"OUTPUT - Data matches: {df.equals(df2)}")
                        
                        # Test has method
                        print(f"\n--- Testing cache.has() ---")
                        exists = cache.has("A", "all_data", "skip", "iqr", "minmax", None)
                        print(f"OUTPUT - Cache exists: {exists}")
                        
                        # Assertions
                        assert df is not None
                        assert df.shape[0] > 0
                        assert df.equals(df2)
                        assert exists == True
                    else:
                        print("OUTPUT - Cache hit failed")
                        assert False, "Cache hit should succeed"
                else:
                    print("OUTPUT - Cache creation failed")
                    print("DEBUG - Checking if data file exists...")
                    print(f"DEBUG - Data file exists: {test_file.exists()}")
                    if test_file.exists():
                        print(f"DEBUG - Data file content:\n{pd.read_csv(test_file)}")
                    assert False, "Cache creation should succeed"
                
            finally:
                os.chdir(original_cwd)


class TestSyntheticIndicator:
    """Test synthetic indicator creation with input/output logging."""
    
    def test_single_indicator(self, capsys):
        """Test single indicator synthetic creation."""
        print("\n=== TEST: Single Indicator Synthetic ===")
        
        # Input data
        df = pd.DataFrame({
            'indicator1': [1.0, 2.0, 3.0, 4.0, 5.0],
            'indicator1_normalized': [0.0, 0.25, 0.5, 0.75, 1.0],
            'indicator2': [10.0, 20.0, 30.0, 40.0, 50.0],
            'indicator2_normalized': [0.0, 0.25, 0.5, 0.75, 1.0]
        })
        
        indicators = ['indicator1']
        
        print(f"INPUT - DataFrame shape: {df.shape}")
        print(f"INPUT - DataFrame columns: {list(df.columns)}")
        print(f"INPUT - Indicators: {indicators}")
        print(f"INPUT - DataFrame:\n{df}")
        
        # Test function
        original, normalized, name = _create_synthetic_indicator(df, indicators)
        
        print(f"OUTPUT - Original values: {original}")
        print(f"OUTPUT - Normalized values: {normalized}")
        print(f"OUTPUT - Name: {name}")
        print(f"OUTPUT - Original matches input: {np.array_equal(original, df['indicator1'].values)}")
        print(f"OUTPUT - Normalized matches input: {np.array_equal(normalized, df['indicator1_normalized'].values)}")
        
        # Assertions
        assert np.array_equal(original, df['indicator1'].values)
        assert np.array_equal(normalized, df['indicator1_normalized'].values)
        assert name == 'indicator1'
    
    def test_multiple_indicators(self, capsys):
        """Test multiple indicators synthetic creation."""
        print("\n=== TEST: Multiple Indicators Synthetic ===")
        
        # Input data
        df = pd.DataFrame({
            'indicator1': [1.0, 2.0, 3.0, 4.0, 5.0],
            'indicator1_normalized': [0.0, 0.25, 0.5, 0.75, 1.0],
            'indicator2': [10.0, 20.0, 30.0, 40.0, 50.0],
            'indicator2_normalized': [0.0, 0.25, 0.5, 0.75, 1.0]
        })
        
        indicators = ['indicator1', 'indicator2']
        
        print(f"INPUT - DataFrame shape: {df.shape}")
        print(f"INPUT - Indicators: {indicators}")
        print(f"INPUT - DataFrame:\n{df}")
        
        # Test function
        original, normalized, name = _create_synthetic_indicator(df, indicators)
        
        print(f"OUTPUT - Original values: {original}")
        print(f"OUTPUT - Normalized values: {normalized}")
        print(f"OUTPUT - Name: {name}")
        
        # Calculate expected values
        expected_original = (df['indicator1'] + df['indicator2']) / 2
        expected_normalized = (df['indicator1_normalized'] + df['indicator2_normalized']) / 2
        
        print(f"OUTPUT - Expected original: {expected_original.values}")
        print(f"OUTPUT - Expected normalized: {expected_normalized.values}")
        print(f"OUTPUT - Original matches expected: {np.allclose(original, expected_original)}")
        print(f"OUTPUT - Normalized matches expected: {np.allclose(normalized, expected_normalized)}")
        
        # Assertions
        assert np.allclose(original, expected_original)
        assert np.allclose(normalized, expected_normalized)
        assert name == 'indicator1_indicator2'
    
    def test_weighted_indicators(self, capsys):
        """Test weighted indicators synthetic creation."""
        print("\n=== TEST: Weighted Indicators Synthetic ===")
        
        # Input data
        df = pd.DataFrame({
            'indicator1': [1.0, 2.0, 3.0, 4.0, 5.0],
            'indicator1_normalized': [0.0, 0.25, 0.5, 0.75, 1.0],
            'indicator2': [10.0, 20.0, 30.0, 40.0, 50.0],
            'indicator2_normalized': [0.0, 0.25, 0.5, 0.75, 1.0]
        })
        
        indicators = ['indicator1', 'indicator2']
        weights = [0.7, 0.3]
        
        print(f"INPUT - DataFrame shape: {df.shape}")
        print(f"INPUT - Indicators: {indicators}")
        print(f"INPUT - Weights: {weights}")
        print(f"INPUT - DataFrame:\n{df}")
        
        # Test function
        original, normalized, name = _create_synthetic_indicator(df, indicators, weights)
        
        print(f"OUTPUT - Original values: {original}")
        print(f"OUTPUT - Normalized values: {normalized}")
        print(f"OUTPUT - Name: {name}")
        
        # Calculate expected weighted values
        expected_original = df['indicator1'] * 0.7 + df['indicator2'] * 0.3
        expected_normalized = df['indicator1_normalized'] * 0.7 + df['indicator2_normalized'] * 0.3
        
        print(f"OUTPUT - Expected original: {expected_original.values}")
        print(f"OUTPUT - Expected normalized: {expected_normalized.values}")
        print(f"OUTPUT - Original matches expected: {np.allclose(original, expected_original)}")
        print(f"OUTPUT - Normalized matches expected: {np.allclose(normalized, expected_normalized)}")
        
        # Assertions
        assert np.allclose(original, expected_original)
        assert np.allclose(normalized, expected_normalized)
        assert name == 'indicator1_indicator2'


class TestComputeFunction:
    """Test compute function with input/output logging."""
    
    def test_compute_high_good(self, capsys):
        """Test compute function with high_good mode."""
        print("\n=== TEST: Compute Function (High Good Mode) ===")
        
        # Input data
        original_values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
        normalized_values = np.array([0, 0.07, 0.13, 0.2, 0.27, 0.33, 0.4, 0.47, 0.53, 0.6, 0.67, 0.73, 0.8, 0.87, 0.93, 1.0])
        indicator_name = "TEST_INDICATOR"
        k = 8
        mode = "high_good"
        algorithm = "kmeans"
        
        print(f"INPUT - Original values: {original_values}")
        print(f"INPUT - Normalized values: {normalized_values}")
        print(f"INPUT - Indicator name: {indicator_name}")
        print(f"INPUT - k: {k}")
        print(f"INPUT - mode: {mode}")
        print(f"INPUT - algorithm: {algorithm}")
        
        # Test function
        tier_labels, boundaries = compute(original_values, normalized_values, indicator_name, k, mode, algorithm)
        
        print(f"OUTPUT - Tier labels: {tier_labels}")
        print(f"OUTPUT - Boundaries count: {len(boundaries)}")
        for i, (label, boundary) in enumerate(zip(tier_labels, boundaries)):
            print(f"OUTPUT - {label}: {boundary}")
        
        # Assertions
        assert len(tier_labels) > 0
        assert len(boundaries) > 0
        assert len(tier_labels) == len(boundaries)
    
    def test_compute_empty_data(self, capsys):
        """Test compute function with empty data."""
        print("\n=== TEST: Compute Function (Empty Data) ===")
        
        # Input data
        original_values = np.array([])
        normalized_values = np.array([])
        indicator_name = "TEST_INDICATOR"
        
        print(f"INPUT - Original values: {original_values}")
        print(f"INPUT - Normalized values: {normalized_values}")
        print(f"INPUT - Indicator name: {indicator_name}")
        
        # Test function
        tier_labels, boundaries = compute(original_values, normalized_values, indicator_name)
        
        print(f"OUTPUT - Tier labels: {tier_labels}")
        print(f"OUTPUT - Boundaries: {boundaries}")
        
        # Assertions
        assert tier_labels == []
        assert boundaries == []


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
