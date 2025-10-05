"""
Test functional scorer service.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.services.scorer import (
    _extract_company_features, _get_company_metadata,
    _score_single_company, score_companies, score_single_company
)


def test_extract_company_features():
    """Test company feature extraction."""
    print("🚀 TESTING EXTRACT COMPANY FEATURES")
    print("=" * 50)
    
    # Test case 1: Normal company data
    print("\n🔄 Test case 1: Normal company data")
    company = {
        "taxcode": "COMP001",
        "sector": "G",
        "cluster_label": 2,
        "yearreport": 2023,
        "STD_RTD97": 1.5,
        "STD_RTD71": 2.3,
        "STD_RTD72": 3.1,
        "other_field": "unrelated"
    }
    
    indicators_all = ["STD_RTD97", "STD_RTD71"]
    indicators_cluster = ["STD_RTD72"]
    
    features = _extract_company_features(company, indicators_all, indicators_cluster)
    
    print(f"✅ Company: {company['taxcode']}")
    print(f"✅ Indicators all: {indicators_all}")
    print(f"✅ Indicators cluster: {indicators_cluster}")
    print(f"✅ Extracted features: {features}")
    
    expected_features = {
        "STD_RTD97": 1.5,
        "STD_RTD71": 2.3,
        "STD_RTD72": 3.1
    }
    print(f"✅ Expected: {expected_features}")
    print(f"✅ Match: {features == expected_features}")
    
    # Test case 2: Missing indicators
    print("\n🔄 Test case 2: Missing indicators")
    company = {
        "taxcode": "COMP002",
        "sector": "H",
        "STD_RTD97": 1.5
    }
    
    indicators_all = ["STD_RTD97", "MISSING_INDICATOR"]
    indicators_cluster = ["STD_RTD72"]
    
    features = _extract_company_features(company, indicators_all, indicators_cluster)
    
    print(f"✅ Company: {company['taxcode']}")
    print(f"✅ Indicators all: {indicators_all}")
    print(f"✅ Indicators cluster: {indicators_cluster}")
    print(f"✅ Extracted features: {features}")
    
    expected_features = {
        "STD_RTD97": 1.5
    }
    print(f"✅ Expected: {expected_features}")
    print(f"✅ Match: {features == expected_features}")
    
    print("✅ Extract company features test completed!\n")


def test_get_company_metadata():
    """Test company metadata extraction."""
    print("🚀 TESTING GET COMPANY METADATA")
    print("=" * 50)
    
    # Test case 1: Complete metadata
    print("\n🔄 Test case 1: Complete metadata")
    company = {
        "taxcode": "COMP001",
        "sector": "G",
        "cluster_label": 2,
        "yearreport": 2023,
        "other_field": "unrelated"
    }
    
    metadata = _get_company_metadata(company)
    
    print(f"✅ Company: {company}")
    print(f"✅ Extracted metadata: {metadata}")
    
    expected_metadata = {
        "taxcode": "COMP001",
        "sector": "G",
        "cluster_label": 2,
        "yearreport": 2023
    }
    print(f"✅ Expected: {expected_metadata}")
    print(f"✅ Match: {metadata == expected_metadata}")
    
    # Test case 2: Missing metadata fields
    print("\n🔄 Test case 2: Missing metadata fields")
    company = {
        "taxcode": "COMP002",
        "other_field": "unrelated"
    }
    
    metadata = _get_company_metadata(company)
    
    print(f"✅ Company: {company}")
    print(f"✅ Extracted metadata: {metadata}")
    
    expected_metadata = {
        "taxcode": "COMP002",
        "sector": "",
        "cluster_label": None,
        "yearreport": ""
    }
    print(f"✅ Expected: {expected_metadata}")
    print(f"✅ Match: {metadata == expected_metadata}")
    
    print("✅ Get company metadata test completed!\n")


def test_score_single_company_mock():
    """Test single company scoring with mock data."""
    print("🚀 TESTING SCORE SINGLE COMPANY (MOCK)")
    print("=" * 50)
    
    # Mock the load_data function
    def mock_load_data(sector=None, cluster_label=None):
        # Create mock data
        mock_data = pd.DataFrame({
            'taxcode': ['COMP001', 'COMP002', 'COMP003'],
            'sector_unique_id': ['G001', 'G002', 'G003'],
            'yearreport': [2023, 2023, 2023],
            'cluster_label': [0, 1, 0],
            'STD_RTD97': [1.0, 2.0, 3.0],
            'STD_RTD71': [10.0, 20.0, 30.0]
        })
        
        mock_outliers = pd.DataFrame({
            'taxcode': ['COMP004'],
            'sector_unique_id': ['G004'],
            'yearreport': [2023],
            'cluster_label': [1],
            'STD_RTD97': [100.0],
            'STD_RTD71': [1000.0]
        })
        
        if sector:
            if cluster_label is not None:
                filtered_data = mock_data[mock_data['cluster_label'] == cluster_label]
                return filtered_data, mock_outliers
            return mock_data, mock_outliers
        else:
            return mock_data, mock_outliers
    
    # Mock the compute function
    def mock_compute(values, indicator_name, k=8, mode="high_good"):
        # Simple mock: return 8 tiers
        tier_labels = ['T8', 'T7', 'T6', 'T5', 'T4', 'T3', 'T2', 'T1']
        boundaries = [
            (float('-inf'), 1.5),
            (1.5, 2.5),
            (2.5, 3.5),
            (3.5, 4.5),
            (4.5, 5.5),
            (5.5, 6.5),
            (6.5, 7.5),
            (7.5, float('inf'))
        ]
        return tier_labels, boundaries
    
    # Patch the functions
    import src.core.tiering.services.scorer as scorer_module
    scorer_module.load_data = mock_load_data
    scorer_module.compute = mock_compute
    
    # Test case 1: Company with all indicators
    print("\n🔄 Test case 1: Company with all indicators")
    company = {
        "taxcode": "COMP001",
        "sector": "G",
        "cluster_label": 0,
        "yearreport": 2023,
        "STD_RTD97": 2.0,  # Should map to T7
        "STD_RTD71": 15.0   # Should map to T7
    }
    
    indicators_all = ["STD_RTD97"]
    indicators_cluster = ["STD_RTD71"]
    
    result = _score_single_company(company, indicators_all, indicators_cluster)
    
    print(f"✅ Company: {company['taxcode']}")
    print(f"✅ Sector: {company['sector']}")
    print(f"✅ Cluster: {company['cluster_label']}")
    print(f"✅ Result: {result}")
    
    # Test case 2: Company with missing indicators
    print("\n🔄 Test case 2: Company with missing indicators")
    company = {
        "taxcode": "COMP002",
        "sector": "H",
        "cluster_label": 1,
        "yearreport": 2023,
        "STD_RTD97": 1.0  # Only has one indicator
    }
    
    result = _score_single_company(company, indicators_all, indicators_cluster)
    
    print(f"✅ Company: {company['taxcode']}")
    print(f"✅ Sector: {company['sector']}")
    print(f"✅ Cluster: {company['cluster_label']}")
    print(f"✅ Result: {result}")
    
    # Test case 3: Company with no cluster_label
    print("\n🔄 Test case 3: Company with no cluster_label")
    company = {
        "taxcode": "COMP003",
        "sector": "G",
        "yearreport": 2023,
        "STD_RTD97": 3.0
    }
    
    result = _score_single_company(company, indicators_all, indicators_cluster)
    
    print(f"✅ Company: {company['taxcode']}")
    print(f"✅ Sector: {company['sector']}")
    print(f"✅ Cluster: {company.get('cluster_label', 'None')}")
    print(f"✅ Result: {result}")
    
    print("✅ Score single company test completed!\n")


def test_score_companies():
    """Test multiple companies scoring."""
    print("🚀 TESTING SCORE COMPANIES")
    print("=" * 50)
    
    # Mock the functions
    def mock_load_data(sector=None, cluster_label=None):
        mock_data = pd.DataFrame({
            'STD_RTD97': [1.0, 2.0, 3.0, 4.0, 5.0],
            'STD_RTD71': [10.0, 20.0, 30.0, 40.0, 50.0]
        })
        return mock_data, None
    
    def mock_compute(values, indicator_name, k=8, mode="high_good"):
        tier_labels = ['T8', 'T7', 'T6', 'T5', 'T4', 'T3', 'T2', 'T1']
        boundaries = [
            (float('-inf'), 1.5),
            (1.5, 2.5),
            (2.5, 3.5),
            (3.5, 4.5),
            (4.5, 5.5),
            (5.5, 6.5),
            (6.5, 7.5),
            (7.5, float('inf'))
        ]
        return tier_labels, boundaries
    
    # Mock config
    class MockConfig:
        features_for_all = ["STD_RTD97"]
        features_for_cluster = ["STD_RTD71"]
        GOOD_BAD_MAPPING = {"STD_RTD97": "high_good", "STD_RTD71": "high_good"}
    
    import src.core.tiering.services.scorer as scorer_module
    scorer_module.load_data = mock_load_data
    scorer_module.compute = mock_compute
    scorer_module.config = MockConfig()
    
    # Test case 1: Multiple valid companies
    print("\n🔄 Test case 1: Multiple valid companies")
    companies = [
        {
            "taxcode": "COMP001",
            "sector": "G",
            "cluster_label": 0,
            "yearreport": 2023,
            "STD_RTD97": 2.0,
            "STD_RTD71": 15.0
        },
        {
            "taxcode": "COMP002",
            "sector": "H",
            "cluster_label": 1,
            "yearreport": 2023,
            "STD_RTD97": 1.0,
            "STD_RTD71": 25.0
        },
        {
            "taxcode": "COMP003",
            "sector": "G",
            "yearreport": 2023,
            "STD_RTD97": 3.0
        }
    ]
    
    results = score_companies(companies)
    
    print(f"✅ Input companies: {len(companies)}")
    print(f"✅ Scored companies: {len(results)}")
    print("\n📊 Results:")
    for result in results:
        print(f"   {result['taxcode']}: {result['indicator_scores']}")
    
    # Test case 2: Empty list
    print("\n🔄 Test case 2: Empty list")
    results = score_companies([])
    
    print(f"✅ Input companies: 0")
    print(f"✅ Scored companies: {len(results)}")
    print(f"✅ Expected: 0")
    
    # Test case 3: Invalid company data
    print("\n🔄 Test case 3: Invalid company data")
    companies = [
        {"taxcode": "COMP001", "STD_RTD97": 2.0},  # Valid
        "invalid_company",  # Invalid
        {"taxcode": "COMP002", "STD_RTD97": 1.0}   # Valid
    ]
    
    results = score_companies(companies)
    
    print(f"✅ Input companies: {len(companies)}")
    print(f"✅ Scored companies: {len(results)}")
    print(f"✅ Expected: 2 (1 invalid filtered out)")
    
    print("✅ Score companies test completed!\n")


def test_score_single_company():
    """Test single company scoring wrapper."""
    print("🚀 TESTING SCORE SINGLE COMPANY WRAPPER")
    print("=" * 50)
    
    # Mock the score_companies function
    def mock_score_companies(companies):
        if not companies:
            return []
        
        company = companies[0]
        return [{
            "taxcode": company.get("taxcode", "UNKNOWN"),
            "sector": company.get("sector", ""),
            "cluster_label": company.get("cluster_label"),
            "yearreport": company.get("yearreport", ""),
            "indicator_scores": {
                "STD_RTD97": "T7" if company.get("STD_RTD97") else None
            }
        }]
    
    import src.core.tiering.services.scorer as scorer_module
    scorer_module.score_companies = mock_score_companies
    
    # Test case 1: Valid company
    print("\n🔄 Test case 1: Valid company")
    company = {
        "taxcode": "COMP001",
        "sector": "G",
        "cluster_label": 0,
        "yearreport": 2023,
        "STD_RTD97": 2.0
    }
    
    result = score_single_company(company)
    
    print(f"✅ Input company: {company}")
    print(f"✅ Result: {result}")
    print(f"✅ Has taxcode: {'taxcode' in result}")
    print(f"✅ Has indicator_scores: {'indicator_scores' in result}")
    
    # Test case 2: Invalid company
    print("\n🔄 Test case 2: Invalid company")
    company = {
        "taxcode": "COMP002",
        "sector": "H"
        # Missing indicators
    }
    
    result = score_single_company(company)
    
    print(f"✅ Input company: {company}")
    print(f"✅ Result: {result}")
    print(f"✅ Empty result: {result == {}}")
    
    print("✅ Score single company wrapper test completed!\n")


if __name__ == "__main__":
    test_extract_company_features()
    test_get_company_metadata()
    test_score_single_company_mock()
    test_score_companies()
    test_score_single_company()
