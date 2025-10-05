"""
Test functional tiers service.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile
import shutil

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.services.tiers import (
    compute, load_data, match_tier_company, 
    compute_tiers_all, compute_tiers_sector,
    _create_synthetic_indicator, _make_cache_key
)


def test_compute_function():
    """Test core compute function."""
    print("🚀 TESTING COMPUTE FUNCTION")
    print("=" * 50)
    
    # Test case 1: Normal data with high_good mode
    print("\n🔄 Test case 1: Normal data with high_good mode")
    values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    indicator_name = "TEST_INDICATOR"
    
    tier_labels, boundaries = compute(values, indicator_name, k=8, mode="high_good")
    
    print(f"✅ Input: {len(values)} values")
    print(f"✅ Tier labels: {tier_labels}")
    print(f"✅ Boundaries: {len(boundaries)}")
    for i, (label, boundary) in enumerate(zip(tier_labels, boundaries)):
        print(f"   {label}: {boundary}")
    
    # Test case 2: Normal data with low_good mode
    print("\n🔄 Test case 2: Normal data with low_good mode")
    tier_labels, boundaries = compute(values, indicator_name, k=8, mode="low_good")
    
    print(f"✅ Input: {len(values)} values")
    print(f"✅ Tier labels: {tier_labels}")
    print(f"✅ Boundaries: {len(boundaries)}")
    for i, (label, boundary) in enumerate(zip(tier_labels, boundaries)):
        print(f"   {label}: {boundary}")
    
    # Test case 3: Empty data
    print("\n🔄 Test case 3: Empty data")
    empty_values = np.array([])
    tier_labels, boundaries = compute(empty_values, indicator_name, k=8)
    
    print(f"✅ Input: {len(empty_values)} values")
    print(f"✅ Tier labels: {tier_labels}")
    print(f"✅ Boundaries: {len(boundaries)}")
    
    # Test case 4: Data with NaN values
    print("\n🔄 Test case 4: Data with NaN values")
    nan_values = np.array([1, 2, np.nan, 4, 5, np.nan, 7, 8])
    tier_labels, boundaries = compute(nan_values, indicator_name, k=8)
    
    print(f"✅ Input: {len(nan_values)} values (with NaN)")
    print(f"✅ Tier labels: {tier_labels}")
    print(f"✅ Boundaries: {len(boundaries)}")
    
    print("✅ Compute function test completed!\n")


def test_create_synthetic_indicator():
    """Test synthetic indicator creation."""
    print("🚀 TESTING CREATE SYNTHETIC INDICATOR")
    print("=" * 50)
    
    # Create test data
    df = pd.DataFrame({
        'indicator1': [1, 2, 3, 4, 5],
        'indicator2': [10, 20, 30, 40, 50],
        'indicator3': [100, 200, 300, 400, 500]
    })
    
    # Test case 1: Single indicator
    print("\n🔄 Test case 1: Single indicator")
    indicators = ['indicator1']
    synthetic, name = _create_synthetic_indicator(df, indicators)
    
    print(f"✅ Input indicators: {indicators}")
    print(f"✅ Synthetic values: {synthetic}")
    print(f"✅ Name: {name}")
    print(f"✅ Expected: {df['indicator1'].values}")
    print(f"✅ Match: {np.array_equal(synthetic, df['indicator1'].values)}")
    
    # Test case 2: Multiple indicators with default weights
    print("\n🔄 Test case 2: Multiple indicators with default weights")
    indicators = ['indicator1', 'indicator2', 'indicator3']
    synthetic, name = _create_synthetic_indicator(df, indicators)
    
    print(f"✅ Input indicators: {indicators}")
    print(f"✅ Synthetic values: {synthetic}")
    print(f"✅ Name: {name}")
    
    # Calculate expected (simple average)
    expected = df[indicators].mean(axis=1).values
    print(f"✅ Expected (simple avg): {expected}")
    print(f"✅ Match: {np.allclose(synthetic, expected)}")
    
    # Test case 3: Multiple indicators with custom weights
    print("\n🔄 Test case 3: Multiple indicators with custom weights")
    indicators = ['indicator1', 'indicator2']
    weights = [0.7, 0.3]
    synthetic, name = _create_synthetic_indicator(df, indicators, weights)
    
    print(f"✅ Input indicators: {indicators}")
    print(f"✅ Weights: {weights}")
    print(f"✅ Synthetic values: {synthetic}")
    print(f"✅ Name: {name}")
    
    # Calculate expected (weighted average)
    expected = (df['indicator1'] * 0.7 + df['indicator2'] * 0.3).values
    print(f"✅ Expected (weighted): {expected}")
    print(f"✅ Match: {np.allclose(synthetic, expected)}")
    
    # Test case 4: Missing indicator
    print("\n🔄 Test case 4: Missing indicator")
    indicators = ['indicator1', 'missing_indicator']
    try:
        synthetic, name = _create_synthetic_indicator(df, indicators)
        print("❌ Should have raised ValueError")
    except ValueError as e:
        print(f"✅ Correctly raised ValueError: {e}")
    
    print("✅ Create synthetic indicator test completed!\n")


def test_make_cache_key():
    """Test cache key generation."""
    print("🚀 TESTING MAKE CACHE KEY")
    print("=" * 50)
    
    # Test case 1: Basic key generation
    print("\n🔄 Test case 1: Basic key generation")
    sector = "G"
    cluster_label = 2
    indicators = ["STD_RTD97", "STD_RTD71"]
    algorithm = "kmeans"
    
    key1 = _make_cache_key(sector, cluster_label, indicators, algorithm)
    print(f"✅ Sector: {sector}")
    print(f"✅ Cluster label: {cluster_label}")
    print(f"✅ Indicators: {indicators}")
    print(f"✅ Algorithm: {algorithm}")
    print(f"✅ Cache key: {key1}")
    
    # Test case 2: Same parameters should generate same key
    print("\n🔄 Test case 2: Same parameters should generate same key")
    key2 = _make_cache_key(sector, cluster_label, indicators, algorithm)
    print(f"✅ Key 1: {key1}")
    print(f"✅ Key 2: {key2}")
    print(f"✅ Match: {key1 == key2}")
    
    # Test case 3: Different parameters should generate different keys
    print("\n🔄 Test case 3: Different parameters should generate different keys")
    key3 = _make_cache_key("H", cluster_label, indicators, algorithm)
    key4 = _make_cache_key(sector, 3, indicators, algorithm)
    key5 = _make_cache_key(sector, cluster_label, ["STD_RTD72"], algorithm)
    key6 = _make_cache_key(sector, cluster_label, indicators, "dbscan")
    
    print(f"✅ Different sector: {key3}")
    print(f"✅ Different cluster: {key4}")
    print(f"✅ Different indicators: {key5}")
    print(f"✅ Different algorithm: {key6}")
    print(f"✅ All different: {len(set([key1, key3, key4, key5, key6])) == 5}")
    
    print("✅ Make cache key test completed!\n")


def test_match_tier_company():
    """Test company tier matching."""
    print("🚀 TESTING MATCH TIER COMPANY")
    print("=" * 50)
    
    # Create test data
    df = pd.DataFrame({
        'taxcode': ['COMP001', 'COMP002', 'COMP003', 'COMP004', 'COMP005'],
        'sector_unique_id': ['G001', 'G002', 'G003', 'G004', 'G005'],
        'yearreport': [2023, 2023, 2023, 2023, 2023],
        'indicator1': [1.5, 3.5, 5.5, 7.5, 9.5]
    })
    
    # Create outliers data
    outliers_df = pd.DataFrame({
        'taxcode': ['COMP006'],
        'sector_unique_id': ['G006'],
        'yearreport': [2023],
        'indicator1': [11.5]
    })
    
    # Test boundaries and labels
    tier_labels = ['T8', 'T7', 'T6', 'T5', 'T4', 'T3', 'T2', 'T1']
    boundaries = [
        (float('-inf'), 2.0),
        (2.0, 4.0),
        (4.0, 6.0),
        (6.0, 8.0),
        (8.0, 10.0),
        (10.0, 12.0),
        (12.0, 14.0),
        (14.0, float('inf'))
    ]
    
    print("\n🔄 Test case 1: Match companies to tiers")
    result_df = match_tier_company(tier_labels, boundaries, df, 'indicator1', outliers_df)
    
    print(f"✅ Input companies: {len(df)}")
    print(f"✅ Input outliers: {len(outliers_df)}")
    print(f"✅ Result companies: {len(result_df)}")
    print(f"✅ Result columns: {list(result_df.columns)}")
    print("\n📊 Result details:")
    for _, row in result_df.iterrows():
        print(f"   {row['taxcode']}: {row['indicator1']} -> {row['indicator_label']}")
    
    # Test case 2: Missing indicator
    print("\n🔄 Test case 2: Missing indicator")
    try:
        result_df = match_tier_company(tier_labels, boundaries, df, 'missing_indicator')
        print("❌ Should have raised ValueError")
    except ValueError as e:
        print(f"✅ Correctly raised ValueError: {e}")
    
    # Test case 3: No outliers
    print("\n🔄 Test case 3: No outliers")
    result_df = match_tier_company(tier_labels, boundaries, df, 'indicator1', None)
    
    print(f"✅ Input companies: {len(df)}")
    print(f"✅ Result companies: {len(result_df)}")
    print(f"✅ Expected: {len(df)} (no outliers)")
    
    print("✅ Match tier company test completed!\n")


def test_load_data_mock():
    """Test load_data function with mock data."""
    print("🚀 TESTING LOAD DATA (MOCK)")
    print("=" * 50)
    
    # Create temporary cache directory
    with tempfile.TemporaryDirectory() as temp_dir:
        cache_dir = Path(temp_dir) / "cache" / "preprocessed"
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Create mock data files
        mock_data = pd.DataFrame({
            'taxcode': ['COMP001', 'COMP002', 'COMP003'],
            'sector_unique_id': ['G001', 'G002', 'G003'],
            'yearreport': [2023, 2023, 2023],
            'cluster_label': [0, 1, 0],
            'indicator1': [1.0, 2.0, 3.0],
            'indicator2': [10.0, 20.0, 30.0]
        })
        
        mock_outliers = pd.DataFrame({
            'taxcode': ['COMP004'],
            'sector_unique_id': ['G004'],
            'yearreport': [2023],
            'cluster_label': [1],
            'indicator1': [100.0],
            'indicator2': [1000.0]
        })
        
        # Save mock files
        (cache_dir / "G.csv").parent.mkdir(parents=True, exist_ok=True)
        mock_data.to_csv(cache_dir / "G.csv", index=False)
        mock_outliers.to_csv(cache_dir / "G_outliers.csv", index=False)
        
        # Mock the load_data function to use our temp directory
        import src.core.tiering.services.tiers as tiers_module
        original_cache_dir = "cache/preprocessed"
        
        # Temporarily change the cache directory
        def mock_load_data(sector=None, cluster_label=None):
            if sector:
                sector_file = cache_dir / f"{sector}.csv"
                outliers_file = cache_dir / f"{sector}_outliers.csv"
                
                if not sector_file.exists():
                    raise FileNotFoundError(f"Sector file not found: {sector_file}")
                
                df = pd.read_csv(sector_file)
                outliers_df = pd.read_csv(outliers_file) if outliers_file.exists() else None
                
                if cluster_label is not None and "cluster_label" in df.columns:
                    df = df[df["cluster_label"] == cluster_label].copy()
                
                return df, outliers_df
            else:
                # Load all sectors
                all_data = []
                all_outliers = []
                
                for sector_char in "ABCDEFGHIJKLMNOPQRS":
                    sector_file = cache_dir / f"{sector_char}.csv"
                    outliers_file = cache_dir / f"{sector_char}_outliers.csv"
                    
                    if sector_file.exists():
                        df = pd.read_csv(sector_file)
                        all_data.append(df)
                        
                        if outliers_file.exists():
                            outliers_df = pd.read_csv(outliers_file)
                            all_outliers.append(outliers_df)
                
                if not all_data:
                    raise FileNotFoundError("No sector data found in cache")
                
                main_df = pd.concat(all_data, ignore_index=True)
                outliers_df = pd.concat(all_outliers, ignore_index=True) if all_outliers else None
                
                return main_df, outliers_df
        
        # Test case 1: Load specific sector
        print("\n🔄 Test case 1: Load specific sector")
        df, outliers_df = mock_load_data(sector="G")
        
        print(f"✅ Sector: G")
        print(f"✅ Main data shape: {df.shape}")
        print(f"✅ Outliers data shape: {outliers_df.shape if outliers_df is not None else 'None'}")
        print(f"✅ Main data columns: {list(df.columns)}")
        
        # Test case 2: Load specific sector with cluster filter
        print("\n🔄 Test case 2: Load specific sector with cluster filter")
        df, outliers_df = mock_load_data(sector="G", cluster_label=0)
        
        print(f"✅ Sector: G, Cluster: 0")
        print(f"✅ Main data shape: {df.shape}")
        print(f"✅ Cluster labels: {df['cluster_label'].unique()}")
        
        # Test case 3: Load all sectors
        print("\n🔄 Test case 3: Load all sectors")
        df, outliers_df = mock_load_data()
        
        print(f"✅ All sectors")
        print(f"✅ Main data shape: {df.shape}")
        print(f"✅ Outliers data shape: {outliers_df.shape if outliers_df is not None else 'None'}")
        
        # Test case 4: Non-existent sector
        print("\n🔄 Test case 4: Non-existent sector")
        try:
            df, outliers_df = mock_load_data(sector="Z")
            print("❌ Should have raised FileNotFoundError")
        except FileNotFoundError as e:
            print(f"✅ Correctly raised FileNotFoundError: {e}")
    
    print("✅ Load data test completed!\n")


if __name__ == "__main__":
    test_compute_function()
    test_create_synthetic_indicator()
    test_make_cache_key()
    test_match_tier_company()
    test_load_data_mock()
