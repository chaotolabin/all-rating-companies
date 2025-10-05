"""
Debug test for full PersistentCache flow.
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

from src.core.tiering.utils.persistent_cache import PersistentCache
from src.core.tiering.utils.io import read_sector_data
from src.core.tiering.utils.preprocess import preprocess


def test_debug_full_flow():
    """Debug full PersistentCache flow."""
    print("\n=== DEBUG: Full PersistentCache Flow ===")
    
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
            })
            
            # Save test data
            test_file = data_dir / "A.csv"
            test_data.to_csv(test_file, index=False)
            
            print(f"INPUT - Created test data shape: {test_data.shape}")
            print(f"INPUT - Test file path: {test_file}")
            
            # Step 1: Test read_sector_data
            print(f"\n--- Step 1: Read Sector Data ---")
            raw_df = read_sector_data("A", "data/all_data")
            print(f"OUTPUT - Raw data shape: {raw_df.shape}")
            print(f"OUTPUT - Raw data columns: {list(raw_df.columns)}")
            
            # Step 2: Test preprocess
            print(f"\n--- Step 2: Preprocess ---")
            features = ['indicator1', 'indicator2']
            df_proc, outliers_df, scaling_params = preprocess(
                raw_df, features=features, 
                null_method="skip", outlier_method="iqr", 
                normalize_method="minmax"
            )
            print(f"OUTPUT - Processed data shape: {df_proc.shape}")
            print(f"OUTPUT - Processed data columns: {list(df_proc.columns)}")
            
            # Step 3: Test PersistentCache
            print(f"\n--- Step 3: PersistentCache ---")
            cache = PersistentCache()
            result = cache.get("A")
            
            if result is not None:
                df, outliers_df = result
                print(f"OUTPUT - Cached data shape: {df.shape}")
                print(f"OUTPUT - Cached data columns: {list(df.columns)}")
                print(f"OUTPUT - Cached data sample:\n{df.head()}")
            else:
                print("OUTPUT - Cache get returned None")
            
        finally:
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_debug_full_flow()
