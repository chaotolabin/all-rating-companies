"""
Debug test for read_sector_data function.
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

from src.core.tiering.utils.io import read_sector_data


def test_debug_read_sector_data():
    """Debug read_sector_data function."""
    print("\n=== DEBUG: Read Sector Data Function ===")
    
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
            print(f"INPUT - File exists: {test_file.exists()}")
            
            # Test read_sector_data
            df = read_sector_data("A", "data/all_data")
            
            if df is not None:
                print(f"OUTPUT - Read data shape: {df.shape}")
                print(f"OUTPUT - Read data columns: {list(df.columns)}")
                print(f"OUTPUT - Read data sample:\n{df.head()}")
            else:
                print("OUTPUT - read_sector_data returned None")
            
        finally:
            os.chdir(original_cwd)


if __name__ == "__main__":
    test_debug_read_sector_data()
