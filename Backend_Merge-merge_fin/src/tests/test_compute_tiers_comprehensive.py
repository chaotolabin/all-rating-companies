"""
Comprehensive test for compute_tiers functions with inverse_scaling.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile
import os
import pytest

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.services.tiers import (
    compute, compute_tiers_all, compute_tiers_sector
)
from src.core.tiering.utils.preprocess import preprocess, inverse_scaling, load_scaling_params
from src.core.tiering.utils.persistent_cache import PersistentCache


class TestComputeTiersComprehensive:
    """Comprehensive test for compute_tiers functions."""
    
    def test_compute_with_inverse_scaling(self, capsys):
        """Test compute function with inverse scaling."""
        print("\n=== TEST: Compute with Inverse Scaling ===")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test data
            original_values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
            normalized_values = np.array([0, 0.07, 0.13, 0.2, 0.27, 0.33, 0.4, 0.47, 0.53, 0.6, 0.67, 0.73, 0.8, 0.87, 0.93, 1.0])
            indicator_name = "TEST_INDICATOR"
            k = 8
            mode = "high_good"
            algorithm = "kmeans"
            
            # Create scaling parameters file
            scaling_params = {
                indicator_name: {
                    'method': 'minmax',
                    'min': 1.0,
                    'max': 16.0,
                    'range': 15.0
                }
            }
            
            scaling_file = Path(temp_dir) / "scaling_params.json"
            import json
            with open(scaling_file, 'w') as f:
                json.dump(scaling_params, f, indent=2)
            
            print(f"INPUT - Original values: {original_values}")
            print(f"INPUT - Normalized values: {normalized_values}")
            print(f"INPUT - Indicator name: {indicator_name}")
            print(f"INPUT - k: {k}")
            print(f"INPUT - mode: {mode}")
            print(f"INPUT - algorithm: {algorithm}")
            print(f"INPUT - Scaling params file: {scaling_file}")
            print(f"INPUT - Scaling params: {scaling_params}")
            
            # Test compute function
            tier_labels, boundaries = compute(
                original_values, normalized_values, indicator_name, 
                k, mode, algorithm, str(scaling_file)
            )
            
            print(f"OUTPUT - Tier labels: {tier_labels}")
            print(f"OUTPUT - Boundaries count: {len(boundaries)}")
            for i, (label, boundary) in enumerate(zip(tier_labels, boundaries)):
                print(f"OUTPUT - {label}: {boundary}")
            
            # Test inverse_scaling function directly
            print(f"\n--- Testing inverse_scaling function ---")
            test_normalized = np.array([0.0, 0.5, 1.0])
            inverse_result = inverse_scaling(test_normalized, indicator_name, scaling_params)
            print(f"INPUT - Normalized values: {test_normalized}")
            print(f"INPUT - Scaling params: {scaling_params[indicator_name]}")
            print(f"OUTPUT - Inverse scaled values: {inverse_result}")
            
            # Verify inverse scaling
            expected_inverse = test_normalized * 15.0 + 1.0  # (x * range) + min
            print(f"OUTPUT - Expected inverse: {expected_inverse}")
            print(f"OUTPUT - Matches expected: {np.allclose(inverse_result, expected_inverse)}")
            
            # Assertions
            assert len(tier_labels) > 0
            assert len(boundaries) > 0
            assert len(tier_labels) == len(boundaries)
            assert np.allclose(inverse_result, expected_inverse)
    
    def test_compute_tiers_all_with_mock_data(self, capsys):
        """Test compute_tiers_all with mock data and scaling parameters."""
        print("\n=== TEST: Compute Tiers All with Mock Data ===")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            import os
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            
            try:
                # Create test data directory
                data_dir = Path("data/all_data")
                data_dir.mkdir(parents=True, exist_ok=True)
                
                # Create test sector data with more samples
                test_data = pd.DataFrame({
                    'taxcode': [f'COMP{i:03d}' for i in range(1, 21)],  # 20 companies
                    'sector_unique_id': [f'A{i:03d}' for i in range(1, 21)],
                    'yearreport': [2023] * 20,
                    'indicator1': [i * 0.5 for i in range(1, 21)],  # 0.5, 1.0, 1.5, ..., 10.0
                    'indicator2': [i * 2.0 for i in range(1, 21)],   # 2.0, 4.0, 6.0, ..., 40.0
                    'indicator1_normalized': [i * 0.05 for i in range(1, 21)],  # 0.05, 0.1, 0.15, ..., 1.0
                    'indicator2_normalized': [i * 0.05 for i in range(1, 21)]   # 0.05, 0.1, 0.15, ..., 1.0
                })
                
                # Save test data
                test_file = data_dir / "A.csv"
                test_data.to_csv(test_file, index=False)
                
                print(f"INPUT - Created test data shape: {test_data.shape}")
                print(f"INPUT - Test data:\n{test_data}")
                print(f"INPUT - Test file path: {test_file}")
                
                # Create scaling parameters file
                scaling_params = {
                    'indicator1': {
                        'method': 'minmax',
                        'min': 1.0,
                        'max': 5.0,
                        'range': 4.0
                    },
                    'indicator2': {
                        'method': 'minmax',
                        'min': 10.0,
                        'max': 50.0,
                        'range': 40.0
                    }
                }
                
                scaling_file = Path(temp_dir) / "scaling_params.json"
                import json
                with open(scaling_file, 'w') as f:
                    json.dump(scaling_params, f, indent=2)
                
                print(f"INPUT - Scaling params file: {scaling_file}")
                print(f"INPUT - Scaling params: {scaling_params}")
                
                # Test compute_tiers_all
                indicators = ['indicator1']
                k = 8  # Use k=8 for 20 data points
                algorithm = "kmeans"
                
                print(f"\n--- Testing compute_tiers_all ---")
                print(f"INPUT - Indicators: {indicators}")
                print(f"INPUT - k: {k}")
                print(f"INPUT - algorithm: {algorithm}")
                
                result = compute_tiers_all(
                    indicators=indicators,
                    k=k,
                    algorithm=algorithm,
                    scaling_params_file=str(scaling_file)
                )
                
                print(f"OUTPUT - Result keys: {list(result.keys())}")
                print(f"OUTPUT - Tier labels: {result.get('tier_labels', [])}")
                print(f"OUTPUT - Boundaries: {result.get('boundaries', [])}")
                print(f"OUTPUT - Result DataFrame shape: {result.get('result_df', pd.DataFrame()).shape}")
                
                if 'result_df' in result and not result['result_df'].empty:
                    print(f"OUTPUT - Result DataFrame columns: {list(result['result_df'].columns)}")
                    print(f"OUTPUT - Result DataFrame sample:\n{result['result_df'].head()}")
                
                # Assertions
                assert 'tier_labels' in result
                assert 'boundaries' in result
                assert 'result_df' in result
                assert len(result['tier_labels']) > 0
                assert len(result['boundaries']) > 0
                
            finally:
                os.chdir(original_cwd)
    
    def test_compute_tiers_sector_with_mock_data(self, capsys):
        """Test compute_tiers_sector with mock data and scaling parameters."""
        print("\n=== TEST: Compute Tiers Sector with Mock Data ===")
        
        with tempfile.TemporaryDirectory() as temp_dir:
            import os
            original_cwd = os.getcwd()
            os.chdir(temp_dir)
            
            try:
                # Create test data directory
                data_dir = Path("data/all_data")
                data_dir.mkdir(parents=True, exist_ok=True)
                
                # Create test sector data with more samples
                test_data = pd.DataFrame({
                    'taxcode': [f'COMP{i:03d}' for i in range(1, 21)],  # 20 companies
                    'sector_unique_id': [f'A{i:03d}' for i in range(1, 21)],
                    'yearreport': [2023] * 20,
                    'indicator1': [i * 0.5 for i in range(1, 21)],  # 0.5, 1.0, 1.5, ..., 10.0
                    'indicator2': [i * 2.0 for i in range(1, 21)],   # 2.0, 4.0, 6.0, ..., 40.0
                    'indicator1_normalized': [i * 0.05 for i in range(1, 21)],  # 0.05, 0.1, 0.15, ..., 1.0
                    'indicator2_normalized': [i * 0.05 for i in range(1, 21)]   # 0.05, 0.1, 0.15, ..., 1.0
                })
                
                # Save test data
                test_file = data_dir / "A.csv"
                test_data.to_csv(test_file, index=False)
                
                print(f"INPUT - Created test data shape: {test_data.shape}")
                print(f"INPUT - Test data:\n{test_data}")
                print(f"INPUT - Test file path: {test_file}")
                
                # Create scaling parameters file
                scaling_params = {
                    'indicator1': {
                        'method': 'minmax',
                        'min': 1.0,
                        'max': 5.0,
                        'range': 4.0
                    },
                    'indicator2': {
                        'method': 'minmax',
                        'min': 10.0,
                        'max': 50.0,
                        'range': 40.0
                    }
                }
                
                scaling_file = Path(temp_dir) / "scaling_params.json"
                import json
                with open(scaling_file, 'w') as f:
                    json.dump(scaling_params, f, indent=2)
                
                print(f"INPUT - Scaling params file: {scaling_file}")
                print(f"INPUT - Scaling params: {scaling_params}")
                
                # Test compute_tiers_sector
                sector = "A"
                indicators = ['indicator1', 'indicator2']
                weights = [0.7, 0.3]
                k = 8  # Use k=8 for 20 data points
                algorithm = "kmeans"
                
                print(f"\n--- Testing compute_tiers_sector ---")
                print(f"INPUT - Sector: {sector}")
                print(f"INPUT - Indicators: {indicators}")
                print(f"INPUT - Weights: {weights}")
                print(f"INPUT - k: {k}")
                print(f"INPUT - algorithm: {algorithm}")
                
                result = compute_tiers_sector(
                    sector=sector,
                    indicators=indicators,
                    weights=weights,
                    k=k,
                    algorithm=algorithm,
                    scaling_params_file=str(scaling_file)
                )
                
                print(f"OUTPUT - Result keys: {list(result.keys())}")
                print(f"OUTPUT - Tier labels: {result.get('tier_labels', [])}")
                print(f"OUTPUT - Boundaries: {result.get('boundaries', [])}")
                print(f"OUTPUT - Result DataFrame shape: {result.get('result_df', pd.DataFrame()).shape}")
                
                if 'result_df' in result and not result['result_df'].empty:
                    print(f"OUTPUT - Result DataFrame columns: {list(result['result_df'].columns)}")
                    print(f"OUTPUT - Result DataFrame sample:\n{result['result_df'].head()}")
                
                # Assertions
                assert 'tier_labels' in result
                assert 'boundaries' in result
                assert 'result_df' in result
                assert len(result['tier_labels']) > 0
                assert len(result['boundaries']) > 0
                
            finally:
                os.chdir(original_cwd)
    
    def test_inverse_scaling_function(self, capsys):
        """Test inverse_scaling function directly."""
        print("\n=== TEST: Inverse Scaling Function ===")
        
        # Test data
        scaling_params = {
            'test_indicator': {
                'method': 'minmax',
                'min': 10.0,
                'max': 50.0,
                'range': 40.0
            }
        }
        
        normalized_values = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        indicator_name = 'test_indicator'
        
        print(f"INPUT - Normalized values: {normalized_values}")
        print(f"INPUT - Indicator name: {indicator_name}")
        print(f"INPUT - Scaling params: {scaling_params[indicator_name]}")
        
        # Test inverse scaling
        result = inverse_scaling(normalized_values, indicator_name, scaling_params)
        
        print(f"OUTPUT - Inverse scaled values: {result}")
        
        # Calculate expected values
        expected = normalized_values * 40.0 + 10.0  # (x * range) + min
        print(f"OUTPUT - Expected values: {expected}")
        print(f"OUTPUT - Matches expected: {np.allclose(result, expected)}")
        
        # Test with std scaling
        scaling_params_std = {
            'test_indicator': {
                'method': 'std',
                'mean': 30.0,
                'std': 10.0
            }
        }
        
        print(f"\n--- Testing std scaling ---")
        print(f"INPUT - Scaling params (std): {scaling_params_std[indicator_name]}")
        
        result_std = inverse_scaling(normalized_values, indicator_name, scaling_params_std)
        
        print(f"OUTPUT - Inverse scaled values (std): {result_std}")
        
        # Calculate expected values for std
        expected_std = normalized_values * 10.0 + 30.0  # (x * std) + mean
        print(f"OUTPUT - Expected values (std): {expected_std}")
        print(f"OUTPUT - Matches expected (std): {np.allclose(result_std, expected_std)}")
        
        # Assertions
        assert np.allclose(result, expected)
        assert np.allclose(result_std, expected_std)
    
    def test_compute_boundaries_function(self, capsys):
        """Test compute_boundaries function."""
        print("\n=== TEST: Compute Boundaries Function ===")
        
        from src.core.tiering.strategies.cluster import ClusterAlgorithm
        
        # Test data
        values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
        labels = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])
        centers = np.array([1.5, 3.5, 5.5, 7.5, 9.5, 11.5, 13.5, 15.5])
        k = 8
        
        print(f"INPUT - Values: {values}")
        print(f"INPUT - Labels: {labels}")
        print(f"INPUT - Centers: {centers}")
        print(f"INPUT - k: {k}")
        
        # Test compute_boundaries
        cluster_algo = ClusterAlgorithm(algorithm="kmeans")
        boundaries = cluster_algo.compute_boundaries(values, labels, centers, k)
        
        print(f"OUTPUT - Boundaries: {boundaries}")
        print(f"OUTPUT - Boundaries count: {len(boundaries)}")
        
        # Assertions
        assert len(boundaries) > 0
        assert len(boundaries) <= k


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
