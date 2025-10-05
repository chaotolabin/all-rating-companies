"""
Simple test for I/O functions.
"""

import sys
from pathlib import Path
import pandas as pd
import tempfile
import os

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.utils.io import read_csv, write_csv, read_sector_data


def test_simple_io():
    """Test I/O functions step by step."""
    print("=== SIMPLE I/O TEST ===")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"Temp directory: {temp_dir}")
        
        # Change to temp directory
        original_cwd = os.getcwd()
        os.chdir(temp_dir)
        print(f"Changed to: {os.getcwd()}")
        
        try:
            # Create test data
            test_data = pd.DataFrame({
                'taxcode': ['COMP001', 'COMP002'],
                'indicator1': [1.0, 2.0]
            })
            
            # Test 1: Direct file operations
            print("\n--- Test 1: Direct file operations ---")
            test_file = Path("test.csv")
            test_data.to_csv(test_file, index=False)
            print(f"Created file: {test_file}")
            print(f"File exists: {test_file.exists()}")
            
            # Test 2: read_csv function
            print("\n--- Test 2: read_csv function ---")
            loaded_data = read_csv(str(test_file))
            print(f"read_csv result: {loaded_data is not None}")
            if loaded_data is not None:
                print(f"Loaded data shape: {loaded_data.shape}")
                print(f"Loaded data:\n{loaded_data}")
            
            # Test 3: Create data directory structure
            print("\n--- Test 3: Create data directory structure ---")
            data_dir = Path("data/all_data")
            data_dir.mkdir(parents=True, exist_ok=True)
            print(f"Created directory: {data_dir}")
            
            # Test 4: Save sector data
            print("\n--- Test 4: Save sector data ---")
            sector_file = data_dir / "A.csv"
            test_data.to_csv(sector_file, index=False)
            print(f"Created sector file: {sector_file}")
            print(f"Sector file exists: {sector_file.exists()}")
            
            # Test 5: read_sector_data function
            print("\n--- Test 5: read_sector_data function ---")
            print(f"Current working directory: {os.getcwd()}")
            print(f"Files in current directory: {list(Path('.').iterdir())}")
            print(f"Files in data directory: {list(data_dir.iterdir())}")
            
            # Try different data_dir parameters
            print("\nTrying read_sector_data with 'data/all_data':")
            result1 = read_sector_data("A", "data/all_data")
            print(f"Result: {result1 is not None}")
            
            print("\nTrying read_sector_data with 'all_data':")
            result2 = read_sector_data("A", "all_data")
            print(f"Result: {result2 is not None}")
            
            print("\nTrying read_sector_data with default:")
            result3 = read_sector_data("A")
            print(f"Result: {result3 is not None}")
            
            # Test 6: Direct path test
            print("\n--- Test 6: Direct path test ---")
            direct_path = Path("data/all_data/A.csv")
            print(f"Direct path: {direct_path}")
            print(f"Direct path exists: {direct_path.exists()}")
            if direct_path.exists():
                direct_data = pd.read_csv(direct_path)
                print(f"Direct read shape: {direct_data.shape}")
                print(f"Direct read data:\n{direct_data}")
        
        finally:
            os.chdir(original_cwd)
            print(f"Restored to: {os.getcwd()}")


if __name__ == "__main__":
    test_simple_io()
