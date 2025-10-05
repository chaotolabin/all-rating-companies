"""
Debug test for load_data function.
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

from src.core.tiering.services.tiers import load_data


def test_debug_load_data():
    """Debug load_data function."""
    print("\n=== DEBUG: Load Data Function ===")
    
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
            print(f"INPUT - Test file path: {test_file}")
            print(f"INPUT - File exists: {test_file.exists()}")
            
            # Test load_data
            indicators = ['indicator1', 'indicator2']
            df, outliers_df = load_data(sector="A", indicators=indicators)
            
            print(f"OUTPUT - Loaded data shape: {df.shape}")
            print(f"OUTPUT - Loaded data columns: {list(df.columns)}")
            print(f"OUTPUT - Loaded data sample:\n{df.head()}")
            print(f"OUTPUT - Outliers shape: {outliers_df.shape if outliers_df is not None else 'None'}")
            
            # Check if normalized columns exist
            normalized_cols = [col for col in df.columns if '_normalized' in col]
            print(f"OUTPUT - Normalized columns: {normalized_cols}")
            
        finally:
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_debug_load_data()
