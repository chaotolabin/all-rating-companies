"""
Test outlier detection with more extreme values.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.utils.preprocess import handle_outliers, preprocess


def test_outlier_detection():
    """Test outlier detection with extreme values."""
    print("🚀 TESTING OUTLIER DETECTION")
    print("=" * 50)
    
    # Create data with clear outliers
    df = pd.DataFrame({
        'feature1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1000, 2000],  # Clear outliers: 1000, 2000
        'feature2': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
        'yearreport': [2021, 2021, 2021, 2021, 2021, 2021, 2021, 2021, 2021, 2021, 2021, 2021]
    })
    
    print("📊 Original data:")
    print(df)
    print(f"Feature1 range: {df['feature1'].min()} - {df['feature1'].max()}")
    print(f"Feature1 stats: mean={df['feature1'].mean():.2f}, std={df['feature1'].std():.2f}")
    
    # Test IQR method
    print("\n🔄 Test 1: IQR method")
    df_iqr, outliers_iqr = handle_outliers(
        df.copy(), ['feature1'], method="iqr", percentile=5.0,
        save_outliers=True, outliers_file="test_iqr_outliers.csv"
    )
    
    print("After IQR processing:")
    print(df_iqr)
    print(f"Feature1 range: {df_iqr['feature1'].min()} - {df_iqr['feature1'].max()}")
    
    if outliers_iqr is not None:
        print(f"Outliers found: {len(outliers_iqr)}")
        print(outliers_iqr)
    else:
        print("No outliers detected with IQR")
    
    # Test percentile method
    print("\n🔄 Test 2: Percentile method")
    df_percentile, outliers_percentile = handle_outliers(
        df.copy(), ['feature1'], method="percentile", percentile=10.0,
        save_outliers=True, outliers_file="test_percentile_outliers.csv"
    )
    
    print("After percentile processing:")
    print(df_percentile)
    print(f"Feature1 range: {df_percentile['feature1'].min()} - {df_percentile['feature1'].max()}")
    
    if outliers_percentile is not None:
        print(f"Outliers found: {len(outliers_percentile)}")
        print(outliers_percentile)
    else:
        print("No outliers detected with percentile")
    
    # Test full preprocessing pipeline
    print("\n🔄 Test 3: Full preprocessing pipeline")
    result_df, outliers_df, scaling_params = preprocess(
        df=df,
        features=['feature1', 'feature2'],
        years=[2021],
        null_method="skip",
        outlier_method="iqr",
        outlier_percentile=5.0,
        normalize_method="minmax",
        save_outliers=True,
        outliers_file="test_full_outliers.csv",
        save_scaling_params=True,
        scaling_params_file="test_full_scaling.json"
    )
    
    print("Full preprocessing result:")
    print(result_df)
    print(f"Shape: {result_df.shape}")
    
    if outliers_df is not None:
        print(f"Outliers found: {len(outliers_df)}")
        print(outliers_df)
    else:
        print("No outliers found in full pipeline")
    
    # Check saved files
    print("\n📁 Test 4: Check saved files")
    files_to_check = [
        "test_iqr_outliers.csv",
        "test_percentile_outliers.csv", 
        "test_full_outliers.csv",
        "test_full_scaling.json"
    ]
    
    for file in files_to_check:
        if Path(file).exists():
            print(f"✅ {file} exists")
            if file.endswith('.csv'):
                df_check = pd.read_csv(file)
                print(f"   Shape: {df_check.shape}")
                if not df_check.empty:
                    print(f"   Columns: {list(df_check.columns)}")
        else:
            print(f"❌ {file} not found")
    
    # Cleanup
    print("\n🧹 Cleanup")
    for file in files_to_check:
        if Path(file).exists():
            Path(file).unlink()
            print(f"Removed {file}")
    
    print("\n🎉 OUTLIER DETECTION TESTS COMPLETED!")


if __name__ == "__main__":
    test_outlier_detection()
