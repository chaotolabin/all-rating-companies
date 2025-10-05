"""
Debug test for synthetic indicator creation.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile
import os

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.services.tiers import _create_synthetic_indicator


def test_debug_synthetic_indicator():
    """Debug synthetic indicator creation."""
    print("\n=== DEBUG: Synthetic Indicator Creation ===")
    
    # Create test data
    test_data = pd.DataFrame({
        'taxcode': [f'COMP{i:03d}' for i in range(1, 21)],
        'sector_unique_id': [f'A{i:03d}' for i in range(1, 21)],
        'yearreport': [2023] * 20,
        'indicator1': [i * 0.5 for i in range(1, 21)],  # 0.5, 1.0, 1.5, ..., 10.0
        'indicator2': [i * 2.0 for i in range(1, 21)],   # 2.0, 4.0, 6.0, ..., 40.0
        'indicator1_normalized': [i * 0.05 for i in range(1, 21)],  # 0.05, 0.1, 0.15, ..., 1.0
        'indicator2_normalized': [i * 0.05 for i in range(1, 21)]   # 0.05, 0.1, 0.15, ..., 1.0
    })
    
    print(f"INPUT - Test data shape: {test_data.shape}")
    print(f"INPUT - Test data columns: {list(test_data.columns)}")
    print(f"INPUT - indicator1 range: {test_data['indicator1'].min()} to {test_data['indicator1'].max()}")
    print(f"INPUT - indicator2 range: {test_data['indicator2'].min()} to {test_data['indicator2'].max()}")
    
    # Test single indicator
    print(f"\n--- Testing single indicator ---")
    indicators = ['indicator1']
    weights = None
    
    synthetic_original, synthetic_normalized, indicator_name = _create_synthetic_indicator(test_data, indicators, weights)
    
    print(f"OUTPUT - Indicator name: {indicator_name}")
    print(f"OUTPUT - Synthetic original shape: {synthetic_original.shape}")
    print(f"OUTPUT - Synthetic normalized shape: {synthetic_normalized.shape}")
    print(f"OUTPUT - Synthetic original: {synthetic_original}")
    print(f"OUTPUT - Synthetic normalized: {synthetic_normalized}")
    
    # Test multiple indicators
    print(f"\n--- Testing multiple indicators ---")
    indicators = ['indicator1', 'indicator2']
    weights = [0.7, 0.3]
    
    synthetic_original, synthetic_normalized, indicator_name = _create_synthetic_indicator(test_data, indicators, weights)
    
    print(f"OUTPUT - Indicator name: {indicator_name}")
    print(f"OUTPUT - Synthetic original shape: {synthetic_original.shape}")
    print(f"OUTPUT - Synthetic normalized shape: {synthetic_normalized.shape}")
    print(f"OUTPUT - Synthetic original: {synthetic_original}")
    print(f"OUTPUT - Synthetic normalized: {synthetic_normalized}")
    
    # Test clustering on synthetic data
    print(f"\n--- Testing clustering on synthetic data ---")
    from src.core.tiering.strategies.kmeans import KMeans
    
    kmeans = KMeans(random_state=42)
    labels, centers = kmeans.cluster(synthetic_normalized, k=8)
    
    print(f"OUTPUT - Labels: {labels}")
    print(f"OUTPUT - Centers: {centers}")
    print(f"OUTPUT - Unique labels: {np.unique(labels)}")
    print(f"OUTPUT - Number of unique labels: {len(np.unique(labels))}")


if __name__ == "__main__":
    test_debug_synthetic_indicator()
