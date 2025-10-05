"""
Debug test for preprocess function.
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

from src.core.tiering.utils.preprocess import preprocess


def test_debug_preprocess():
    """Debug preprocess function."""
    print("\n=== DEBUG: Preprocess Function ===")
    
    # Create test data
    test_data = pd.DataFrame({
        'taxcode': [f'COMP{i:03d}' for i in range(1, 21)],  # 20 companies
        'sector_unique_id': [f'A{i:03d}' for i in range(1, 21)],
        'yearreport': [2023] * 20,
        'indicator1': [i * 0.5 for i in range(1, 21)],  # 0.5, 1.0, 1.5, ..., 10.0
        'indicator2': [i * 2.0 for i in range(1, 21)],   # 2.0, 4.0, 6.0, ..., 40.0
    })
    
    print(f"INPUT - Original data shape: {test_data.shape}")
    print(f"INPUT - Original data:\n{test_data}")
    
    # Test preprocess with different parameters
    features = ['indicator1', 'indicator2']
    
    print(f"\n--- Testing preprocess with skip null handling ---")
    df_proc, outliers_df, scaling_params = preprocess(
        test_data, features=features, 
        null_method="skip", outlier_method="iqr", 
        normalize_method="minmax"
    )
    
    print(f"OUTPUT - Processed data shape: {df_proc.shape}")
    print(f"OUTPUT - Processed data:\n{df_proc}")
    print(f"OUTPUT - Outliers shape: {outliers_df.shape if outliers_df is not None else 'None'}")
    print(f"OUTPUT - Scaling params: {scaling_params}")
    
    print(f"\n--- Testing preprocess with none null handling ---")
    df_proc2, outliers_df2, scaling_params2 = preprocess(
        test_data, features=features, 
        null_method="none", outlier_method="none", 
        normalize_method="minmax"
    )
    
    print(f"OUTPUT - Processed data shape: {df_proc2.shape}")
    print(f"OUTPUT - Processed data:\n{df_proc2}")
    print(f"OUTPUT - Outliers shape: {outliers_df2.shape if outliers_df2 is not None else 'None'}")


if __name__ == "__main__":
    test_debug_preprocess()
