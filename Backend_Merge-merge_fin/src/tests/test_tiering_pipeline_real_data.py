"""
Comprehensive pipeline tests with real data from sectors A-S.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import time
import tempfile
import os
import pytest
import logging

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.services.tiers import (
    compute, compute_tiers_all, compute_tiers_sector, load_data
)
from src.core.tiering.utils.io import get_available_sectors, read_sector_data
from src.core.tiering.utils.preprocess import preprocess
from src.core.tiering.utils.persistent_cache import PersistentCache
from src.tests.benchmark_utils import (
    benchmark_performance, benchmark_multiple, print_performance_summary,
    benchmark_pipeline_stage
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TestTieringPipelineRealData:
    """Test tiering pipeline with real data from sectors A-S."""
    
    @pytest.fixture(scope="class")
    def available_sectors(self):
        """Get available sectors from real data."""
        sectors = get_available_sectors("data/all_data")
        logger.info(f"📁 Available sectors: {sectors}")
        return sectors
    
    @pytest.fixture(scope="class")
    def sample_indicators(self):
        """Get sample indicators from real data."""
        # Try to read a sample sector to get available indicators
        sample_sector = "A"
        df = read_sector_data(sample_sector, "data/all_data")
        
        if df is not None:
            # Get quantitative columns (exclude non-numeric columns)
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            # Remove common non-indicator columns
            exclude_cols = {'yearreport', 'length_report'}
            indicators = [col for col in numeric_cols if col not in exclude_cols]
            logger.info(f"📊 Sample indicators from sector {sample_sector}: {indicators[:10]}...")  # Show first 10
            return indicators[:5]  # Return first 5 indicators for testing
        else:
            # Fallback indicators if no data available
            return ['STD_RTD97', 'STD_RTD91', 'STD_RTD72', 'STD_RTD61', 'STD_RTD51']
    
    @benchmark_performance
    def test_load_real_sector_data(self, available_sectors):
        """Test loading real sector data."""
        logger.info("\n=== TEST: Load Real Sector Data ===")
        
        results = {}
        
        for sector in available_sectors[:5]:  # Test first 5 sectors
            logger.info(f"📂 Loading sector {sector}...")
            
            df = read_sector_data(sector, "data/all_data")
            
            if df is not None:
                results[sector] = {
                    'shape': df.shape,
                    'columns': list(df.columns),
                    'memory_usage': df.memory_usage(deep=True).sum() / 1024 / 1024  # MB
                }
                logger.info(f"✅ Sector {sector}: {df.shape[0]} rows, {df.shape[1]} columns")
            else:
                results[sector] = None
                logger.warning(f"⚠️  Sector {sector}: No data found")
        
        logger.info(f"📊 Loaded {len([r for r in results.values() if r is not None])} sectors successfully")
        return results
    
    @benchmark_performance
    def test_preprocess_real_data(self, available_sectors, sample_indicators):
        """Test preprocessing real sector data."""
        logger.info("\n=== TEST: Preprocess Real Data ===")
        
        results = {}
        
        for sector in available_sectors[:3]:  # Test first 3 sectors
            logger.info(f"🔄 Preprocessing sector {sector}...")
            
            df = read_sector_data(sector, "data/all_data")
            
            if df is not None:
                # Use available indicators from the data
                available_indicators = [ind for ind in sample_indicators if ind in df.columns]
                
                if available_indicators:
                    try:
                        df_proc, outliers_df, scaling_params = preprocess(
                            df, features=available_indicators,
                            null_method="skip", outlier_method="iqr",
                            normalize_method="minmax"
                        )
                        
                        results[sector] = {
                            'original_shape': df.shape,
                            'processed_shape': df_proc.shape,
                            'indicators_used': available_indicators,
                            'outliers_count': len(outliers_df) if outliers_df is not None else 0,
                            'scaling_params': list(scaling_params.keys())
                        }
                        
                        logger.info(f"✅ Sector {sector}: {df.shape} -> {df_proc.shape}")
                        
                    except Exception as e:
                        results[sector] = {'error': str(e)}
                        logger.error(f"❌ Sector {sector}: {e}")
                else:
                    results[sector] = {'error': 'No valid indicators found'}
                    logger.warning(f"⚠️  Sector {sector}: No valid indicators found")
            else:
                results[sector] = None
                logger.warning(f"⚠️  Sector {sector}: No data found")
        
        return results
    
    @benchmark_performance
    def test_persistent_cache_real_data(self, available_sectors, sample_indicators):
        """Test persistent cache with real data."""
        logger.info("\n=== TEST: Persistent Cache Real Data ===")
        
        cache = PersistentCache()
        results = {}
        
        for sector in available_sectors[:3]:  # Test first 3 sectors
            logger.info(f"💾 Testing cache for sector {sector}...")
            
            try:
                # Test cache miss (first call)
                start_time = time.time()
                result = cache.get(sector)
                cache_time = time.time() - start_time
                
                if result is not None:
                    df, outliers_df = result
                    
                    results[sector] = {
                        'cache_time': cache_time,
                        'data_shape': df.shape,
                        'outliers_shape': outliers_df.shape if outliers_df is not None else (0, 0),
                        'cache_hit': cache.has(sector)
                    }
                    
                    logger.info(f"✅ Sector {sector}: Cache loaded in {cache_time:.4f}s")
                else:
                    results[sector] = {'error': 'Cache get returned None'}
                    logger.error(f"❌ Sector {sector}: Cache get returned None")
                    
            except Exception as e:
                results[sector] = {'error': str(e)}
                logger.error(f"❌ Sector {sector}: {e}")
        
        return results
    
    @benchmark_performance
    def test_compute_tiers_single_sector(self, available_sectors, sample_indicators):
        """Test compute_tiers_sector with real data."""
        logger.info("\n=== TEST: Compute Tiers Single Sector ===")
        
        results = {}
        
        for sector in available_sectors[:3]:  # Test first 3 sectors
            logger.info(f"🎯 Computing tiers for sector {sector}...")
            
            try:
                # Get available indicators for this sector
                df = read_sector_data(sector, "data/all_data")
                
                if df is not None:
                    available_indicators = [ind for ind in sample_indicators if ind in df.columns]
                    
                    if len(available_indicators) >= 1:
                        # Use first available indicator
                        indicators = [available_indicators[0]]
                        k = min(8, len(df) // 2)  # Adaptive k based on data size
                        
                        logger.info(f"📊 Using indicators: {indicators}, k={k}")
                        
                        result = compute_tiers_sector(
                            sector=sector,
                            indicators=indicators,
                            k=k,
                            algorithm="kmeans"
                        )
                        
                        results[sector] = {
                            'indicators': indicators,
                            'k': k,
                            'tier_labels': result.get('tier_labels', []),
                            'boundaries_count': len(result.get('boundaries', [])),
                            'result_df_shape': result.get('result_df', pd.DataFrame()).shape,
                            'success': True
                        }
                        
                        logger.info(f"✅ Sector {sector}: {len(result.get('tier_labels', []))} tiers computed")
                        
                    else:
                        results[sector] = {'error': 'No valid indicators found'}
                        logger.warning(f"⚠️  Sector {sector}: No valid indicators found")
                else:
                    results[sector] = {'error': 'No data found'}
                    logger.warning(f"⚠️  Sector {sector}: No data found")
                    
            except Exception as e:
                results[sector] = {'error': str(e)}
                logger.error(f"❌ Sector {sector}: {e}")
        
        return results
    
    @benchmark_performance
    def test_compute_tiers_multiple_indicators(self, available_sectors, sample_indicators):
        """Test compute_tiers_sector with multiple indicators."""
        logger.info("\n=== TEST: Compute Tiers Multiple Indicators ===")
        
        results = {}
        
        for sector in available_sectors[:2]:  # Test first 2 sectors
            logger.info(f"🎯 Computing tiers for sector {sector} with multiple indicators...")
            
            try:
                # Get available indicators for this sector
                df = read_sector_data(sector, "data/all_data")
                
                if df is not None:
                    available_indicators = [ind for ind in sample_indicators if ind in df.columns]
                    
                    if len(available_indicators) >= 2:
                        # Use first 2 available indicators
                        indicators = available_indicators[:2]
                        weights = [0.7, 0.3]
                        k = min(8, len(df) // 2)  # Adaptive k based on data size
                        
                        logger.info(f"📊 Using indicators: {indicators}, weights: {weights}, k={k}")
                        
                        result = compute_tiers_sector(
                            sector=sector,
                            indicators=indicators,
                            weights=weights,
                            k=k,
                            algorithm="kmeans"
                        )
                        
                        results[sector] = {
                            'indicators': indicators,
                            'weights': weights,
                            'k': k,
                            'tier_labels': result.get('tier_labels', []),
                            'boundaries_count': len(result.get('boundaries', [])),
                            'result_df_shape': result.get('result_df', pd.DataFrame()).shape,
                            'success': True
                        }
                        
                        logger.info(f"✅ Sector {sector}: {len(result.get('tier_labels', []))} tiers computed")
                        
                    else:
                        results[sector] = {'error': 'Not enough indicators found'}
                        logger.warning(f"⚠️  Sector {sector}: Not enough indicators found")
                else:
                    results[sector] = {'error': 'No data found'}
                    logger.warning(f"⚠️  Sector {sector}: No data found")
                    
            except Exception as e:
                results[sector] = {'error': str(e)}
                logger.error(f"❌ Sector {sector}: {e}")
        
        return results
    
    @benchmark_performance
    def test_compute_tiers_all_sectors(self, sample_indicators):
        """Test compute_tiers_all with real data."""
        logger.info("\n=== TEST: Compute Tiers All Sectors ===")
        
        try:
            # Use first available indicator
            indicators = [sample_indicators[0]] if sample_indicators else ['STD_RTD97']
            
            logger.info(f"📊 Computing tiers for all sectors with indicator: {indicators}")
            
            result = compute_tiers_all(
                indicators=indicators,
                k=8,
                algorithm="kmeans"
            )
            
            results = {
                'indicators': indicators,
                'tier_labels': result.get('tier_labels', []),
                'boundaries_count': len(result.get('boundaries', [])),
                'result_df_shape': result.get('result_df', pd.DataFrame()).shape,
                'success': True
            }
            
            logger.info(f"✅ All sectors: {len(result.get('tier_labels', []))} tiers computed")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ All sectors: {e}")
            return {'error': str(e), 'success': False}
    
    def test_full_pipeline_benchmark(self, available_sectors, sample_indicators):
        """Benchmark the full pipeline with multiple functions."""
        logger.info("\n=== BENCHMARK: Full Pipeline Performance ===")
        
        # Define functions to benchmark
        functions_to_benchmark = [
            self.test_load_real_sector_data,
            self.test_preprocess_real_data,
            self.test_persistent_cache_real_data,
            self.test_compute_tiers_single_sector,
            self.test_compute_tiers_multiple_indicators,
            self.test_compute_tiers_all_sectors
        ]
        
        # Run benchmark
        results = benchmark_multiple(
            functions_to_benchmark,
            available_sectors,
            sample_indicators
        )
        
        # Print summary
        print_performance_summary(results)
        
        # Assertions
        successful_tests = [name for name, data in results.items() if data['success']]
        assert len(successful_tests) >= 4, f"Expected at least 4 successful tests, got {len(successful_tests)}"
        
        logger.info(f"🎉 Pipeline benchmark completed: {len(successful_tests)}/{len(functions_to_benchmark)} tests passed")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
