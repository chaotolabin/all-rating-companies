"""
Test enhanced preprocessing with outliers and scaling parameters.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import json

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.utils.preprocess import (
    preprocess, handle_outliers, normalize, 
    inverse_scaling, load_scaling_params
)


def test_enhanced_preprocessing():
    """Test enhanced preprocessing with outliers and scaling parameters."""
    print("🚀 TESTING ENHANCED PREPROCESSING")
    print("=" * 60)
    
    # Create test data with outliers
    df = pd.DataFrame({
        'feature1': [1, 2, 3, 4, 5, 100, 200],  # Clear outliers: 100, 200
        'feature2': [10, 20, 30, 40, 50, 60, 70],
        'yearreport': [2021, 2021, 2022, 2022, 2023, 2023, 2023]
    })
    
    print("📊 Original data:")
    print(df)
    print(f"Shape: {df.shape}")
    print(f"Feature1 range: {df['feature1'].min()} - {df['feature1'].max()}")
    print(f"Feature2 range: {df['feature2'].min()} - {df['feature2'].max()}")
    
    # Test 1: Enhanced preprocessing with outliers and scaling
    print("\n🔄 Test 1: Enhanced preprocessing")
    result_df, outliers_df, scaling_params = preprocess(
        df=df,
        features=['feature1', 'feature2'],
        years=[2021, 2022, 2023],
        null_method="skip",
        outlier_method="iqr",
        outlier_percentile=5.0,
        normalize_method="minmax",
        save_outliers=True,
        outliers_file="test_outliers.csv",
        save_scaling_params=True,
        scaling_params_file="test_scaling_params.json"
    )
    
    print("Preprocessed result:")
    print(result_df)
    print(f"Shape: {result_df.shape}")
    print(f"Columns: {list(result_df.columns)}")
    
    # Check outliers
    if outliers_df is not None:
        print(f"\n📊 Outliers found: {len(outliers_df)} rows")
        print(outliers_df)
    else:
        print("\n📊 No outliers found")
    
    # Check scaling parameters
    if scaling_params:
        print(f"\n⚙️ Scaling parameters:")
        for feature, params in scaling_params.items():
            print(f"  {feature}: {params}")
    else:
        print("\n⚙️ No scaling parameters")
    
    # Test 2: Test inverse scaling
    print("\n🔄 Test 2: Inverse scaling")
    if scaling_params:
        # Test inverse scaling for feature1
        if 'feature1' in scaling_params:
            # Get normalized values
            norm_values = result_df['feature1_normalized'].dropna().values
            print(f"Normalized values: {norm_values[:5]}...")
            
            # Inverse scale
            original_values = inverse_scaling(norm_values, 'feature1', scaling_params)
            print(f"Inverse scaled values: {original_values[:5]}...")
            
            # Compare with original (should be close after outlier clipping)
            original_clipped = result_df['feature1'].dropna().values
            print(f"Original clipped values: {original_clipped[:5]}...")
            
            # Check if inverse scaling works correctly
            diff = np.abs(original_values - original_clipped)
            max_diff = np.max(diff)
            print(f"Max difference: {max_diff:.6f}")
            
            if max_diff < 1e-6:
                print("✅ Inverse scaling works correctly!")
            else:
                print("❌ Inverse scaling has issues")
    
    # Test 3: Test individual functions
    print("\n🔄 Test 3: Individual functions")
    
    # Test handle_outliers
    df_test = df.copy()
    df_processed, outliers = handle_outliers(
        df_test, ['feature1'], method="iqr", percentile=5.0,
        save_outliers=True, outliers_file="test_outliers_individual.csv"
    )
    
    print("Individual outliers test:")
    print(f"Processed shape: {df_processed.shape}")
    if outliers is not None:
        print(f"Outliers found: {len(outliers)}")
        print(outliers)
    
    # Test normalize
    df_norm, scaling_params_norm = normalize(
        df_test, ['feature1'], method="minmax",
        save_params=True, params_file="test_scaling_individual.json"
    )
    
    print("Individual normalization test:")
    print(f"Normalized shape: {df_norm.shape}")
    print(f"Scaling params: {scaling_params_norm}")
    
    # Test 4: Load scaling parameters
    print("\n🔄 Test 4: Load scaling parameters")
    try:
        loaded_params = load_scaling_params("test_scaling_individual.json")
        print("Loaded scaling parameters:")
        print(json.dumps(loaded_params, indent=2))
        print("✅ Loading scaling parameters works!")
    except Exception as e:
        print(f"❌ Failed to load scaling parameters: {e}")
    
    # Test 5: Check saved files
    print("\n📁 Test 5: Check saved files")
    files_to_check = [
        "test_outliers.csv",
        "test_scaling_params.json", 
        "test_outliers_individual.csv",
        "test_scaling_individual.json"
    ]
    
    for file in files_to_check:
        if Path(file).exists():
            print(f"✅ {file} exists")
            if file.endswith('.csv'):
                df_check = pd.read_csv(file)
                print(f"   Shape: {df_check.shape}")
            elif file.endswith('.json'):
                with open(file, 'r') as f:
                    data = json.load(f)
                print(f"   Keys: {list(data.keys())}")
        else:
            print(f"❌ {file} not found")
    
    # Cleanup
    print("\n🧹 Cleanup")
    for file in files_to_check:
        if Path(file).exists():
            Path(file).unlink()
            print(f"Removed {file}")
    
    print("\n🎉 ALL ENHANCED PREPROCESSING TESTS COMPLETED!")


if __name__ == "__main__":
    test_enhanced_preprocessing()
