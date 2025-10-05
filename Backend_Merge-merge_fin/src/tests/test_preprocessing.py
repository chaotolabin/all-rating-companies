"""
Test preprocessing functions with console output for verification.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from src.core.tiering.utils.preprocess import (
    filter_years, handle_nulls, compute_bounds, handle_outliers, 
    normalize, preprocess, clip_outliers, scale_vector
)


def test_filter_years():
    """Test filter_years function."""
    print("\n=== TESTING filter_years ===")
    
    # Create test data
    df = pd.DataFrame({
        'yearreport': [2020, 2021, 2022, 2023, 2024],
        'value': [1, 2, 3, 4, 5],
        'indicator': ['A', 'B', 'C', 'D', 'E']
    })
    
    print("Input DataFrame:")
    print(df)
    print(f"Shape: {df.shape}")
    
    # Test filtering
    result = filter_years(df, [2021, 2022, 2023])
    
    print("\nFiltered DataFrame (years 2021-2023):")
    print(result)
    print(f"Shape: {result.shape}")
    
    assert len(result) == 3
    assert set(result['yearreport']) == {2021, 2022, 2023}
    print("✅ filter_years test passed!")


def test_handle_nulls():
    """Test handle_nulls function."""
    print("\n=== TESTING handle_nulls ===")
    
    # Create test data with nulls
    df = pd.DataFrame({
        'feature1': [1, 2, np.nan, 4, np.nan],
        'feature2': [np.nan, 2, 3, np.nan, 5],
        'feature3': [1, 2, 3, 4, 5]
    })
    
    print("Input DataFrame:")
    print(df)
    print(f"Shape: {df.shape}")
    print(f"Null counts: {df.isnull().sum().to_dict()}")
    
    # Test skip method
    result_skip = handle_nulls(df, ['feature1', 'feature2'], method="skip")
    print("\nAfter skip method:")
    print(result_skip)
    print(f"Shape: {result_skip.shape}")
    
    # Test median method
    result_median = handle_nulls(df, ['feature1', 'feature2'], method="median")
    print("\nAfter median method:")
    print(result_median)
    print(f"Shape: {result_median.shape}")
    
    # Skip method should remove rows where ANY feature is null
    # In our test data, only row 1 has both features non-null
    assert len(result_skip) == 1  # Only row 1 kept (both features non-null)
    assert len(result_median) == 5  # All rows kept, nulls filled
    print("✅ handle_nulls test passed!")


def test_compute_bounds():
    """Test compute_bounds function."""
    print("\n=== TESTING compute_bounds ===")
    
    # Create test data with outliers
    data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100])  # 100 is outlier
    series = pd.Series(data)
    
    print("Input Series:")
    print(series)
    print(f"Stats: min={series.min()}, max={series.max()}, mean={series.mean():.2f}")
    
    # Test IQR method
    lower_iqr, upper_iqr = compute_bounds(series, method="iqr")
    print(f"\nIQR bounds: lower={lower_iqr}, upper={upper_iqr}")
    
    # Test percentile method
    lower_perc, upper_perc = compute_bounds(series, method="percentile", percentile=10)
    print(f"Percentile bounds (10%): lower={lower_perc}, upper={upper_perc}")
    
    assert lower_iqr is not None and upper_iqr is not None
    assert lower_perc is not None and upper_perc is not None
    print("✅ compute_bounds test passed!")


def test_handle_outliers():
    """Test handle_outliers function."""
    print("\n=== TESTING handle_outliers ===")
    
    # Create test data with outliers
    df = pd.DataFrame({
        'feature1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100],  # 100 is outlier
        'feature2': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    })
    
    print("Input DataFrame:")
    print(df)
    print(f"Feature1 stats: min={df['feature1'].min()}, max={df['feature1'].max()}")
    
    # Test IQR method
    result = handle_outliers(df, ['feature1', 'feature2'], method="iqr")
    
    print("\nAfter outlier handling (IQR):")
    print(result)
    print(f"Feature1 stats: min={result['feature1'].min()}, max={result['feature1'].max()}")
    
    assert result['feature1'].max() < 100  # Outlier should be clipped
    print("✅ handle_outliers test passed!")


def test_normalize():
    """Test normalize function."""
    print("\n=== TESTING normalize ===")
    
    # Create test data
    df = pd.DataFrame({
        'feature1': [1, 2, 3, 4, 5],
        'feature2': [10, 20, 30, 40, 50]
    })
    
    print("Input DataFrame:")
    print(df)
    print(f"Feature1 range: {df['feature1'].min()} - {df['feature1'].max()}")
    print(f"Feature2 range: {df['feature2'].min()} - {df['feature2'].max()}")
    
    # Test minmax normalization
    result_minmax = normalize(df, ['feature1', 'feature2'], method="minmax")
    print("\nAfter minmax normalization:")
    print(result_minmax)
    print(f"Feature1_normalized range: {result_minmax['feature1_normalized'].min():.3f} - {result_minmax['feature1_normalized'].max():.3f}")
    
    # Test std normalization
    result_std = normalize(df, ['feature1', 'feature2'], method="std")
    print("\nAfter std normalization:")
    print(result_std)
    print(f"Feature1_normalized mean: {result_std['feature1_normalized'].mean():.3f}, std: {result_std['feature1_normalized'].std():.3f}")
    
    # Test none normalization
    result_none = normalize(df, ['feature1', 'feature2'], method="none")
    print("\nAfter none normalization:")
    print(result_none)
    print(f"Columns: {list(result_none.columns)}")
    
    # Check minmax values are in [0, 1] range
    norm1 = result_minmax['feature1_normalized'].dropna()
    norm2 = result_minmax['feature2_normalized'].dropna()
    assert norm1.min() >= 0 and norm1.max() <= 1
    assert norm2.min() >= 0 and norm2.max() <= 1
    
    # Check std values have mean ~0 and std ~1
    std1 = result_std['feature1_normalized'].dropna()
    std2 = result_std['feature2_normalized'].dropna()
    assert abs(std1.mean()) < 0.01  # Mean should be ~0
    assert abs(std1.std() - 1.0) < 0.2  # Std should be ~1 (relaxed tolerance)
    
    # Check none method doesn't create normalized columns
    assert not any('_normalized' in col for col in result_none.columns)
    
    print("✅ normalize test passed!")


def test_preprocess_pipeline():
    """Test complete preprocessing pipeline."""
    print("\n=== TESTING preprocess pipeline ===")
    
    # Create comprehensive test data
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        'yearreport': np.random.choice([2020, 2021, 2022, 2023], n),
        'feature1': np.random.normal(10, 2, n),
        'feature2': np.random.normal(100, 10, n),
        'feature3': np.random.normal(5, 1, n)
    })
    
    # Add some nulls and outliers
    df.loc[10:15, 'feature1'] = np.nan
    df.loc[20:25, 'feature2'] = np.nan
    df.loc[5, 'feature1'] = 50  # Outlier
    df.loc[10, 'feature2'] = 200  # Outlier
    
    print("Input DataFrame:")
    print(df.head(10))
    print(f"Shape: {df.shape}")
    print(f"Null counts: {df.isnull().sum().to_dict()}")
    
    # Test complete pipeline
    result = preprocess(
        df=df,
        features=['feature1', 'feature2', 'feature3'],
        years=[2021, 2022, 2023],
        null_method="skip",
        outlier_method="iqr",
        outlier_percentile=5.0,
        normalize_method="minmax"
    )
    
    print("\nAfter preprocessing:")
    print(result.head(10))
    print(f"Shape: {result.shape}")
    print(f"Columns: {list(result.columns)}")
    
    # Check if normalized columns exist
    norm_cols = [col for col in result.columns if col.endswith('_normalized')]
    print(f"Normalized columns: {norm_cols}")
    
    assert len(result) < len(df)  # Some rows should be filtered out
    assert len(norm_cols) == 3  # Should have 3 normalized columns
    print("✅ preprocess pipeline test passed!")


def test_vector_functions():
    """Test vector processing functions."""
    print("\n=== TESTING vector functions ===")
    
    # Create test vector with outliers
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100])
    
    print("Input vector:")
    print(x)
    print(f"Range: {x.min()} - {x.max()}")
    
    # Test clip_outliers
    clipped = clip_outliers(x, method="iqr")
    print(f"\nAfter clipping outliers (IQR):")
    print(clipped)
    print(f"Range: {clipped.min()} - {clipped.max()}")
    
    # Test scale_vector
    scaled = scale_vector(clipped)
    print(f"\nAfter scaling:")
    print(scaled)
    print(f"Range: {scaled.min():.3f} - {scaled.max():.3f}")
    
    assert clipped.max() < 100  # Outlier should be clipped
    assert scaled.min() >= 0 and scaled.max() <= 1  # Should be in [0,1] range
    print("✅ vector functions test passed!")


def run_all_tests():
    """Run all preprocessing tests."""
    print("🚀 STARTING PREPROCESSING TESTS")
    print("=" * 50)
    
    try:
        test_filter_years()
        test_handle_nulls()
        test_compute_bounds()
        test_handle_outliers()
        test_normalize()
        test_preprocess_pipeline()
        test_vector_functions()
        
        print("\n" + "=" * 50)
        print("🎉 ALL PREPROCESSING TESTS PASSED!")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        raise


if __name__ == "__main__":
    run_all_tests()
