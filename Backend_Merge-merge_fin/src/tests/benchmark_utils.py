"""
Performance benchmarking utilities for tiering pipeline.
"""

import time
import functools
import logging
from typing import Callable, Any, Dict, List, Optional
from pathlib import Path
import pandas as pd
import numpy as np


def benchmark_performance(func: Callable) -> Callable:
    """
    Decorator to benchmark function performance.
    
    Args:
        func: Function to benchmark
        
    Returns:
        Decorated function with performance logging
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(__name__)
        
        # Start timing
        start_time = time.time()
        start_memory = _get_memory_usage()
        
        logger.info(f"🚀 Starting {func.__name__}...")
        
        try:
            # Execute function
            result = func(*args, **kwargs)
            
            # End timing
            end_time = time.time()
            end_memory = _get_memory_usage()
            
            execution_time = end_time - start_time
            memory_used = end_memory - start_memory
            
            logger.info(f"✅ {func.__name__} completed in {execution_time:.4f}s")
            logger.info(f"📊 Memory usage: {memory_used:.2f} MB")
            
            # Add performance info to result if it's a dict
            if isinstance(result, dict):
                result['_performance'] = {
                    'execution_time': execution_time,
                    'memory_used': memory_used,
                    'function_name': func.__name__
                }
            
            return result
            
        except Exception as e:
            end_time = time.time()
            execution_time = end_time - start_time
            
            logger.error(f"❌ {func.__name__} failed after {execution_time:.4f}s: {e}")
            raise
            
    return wrapper


def benchmark_multiple(funcs: List[Callable], *args, **kwargs) -> Dict[str, Dict[str, Any]]:
    """
    Benchmark multiple functions with the same arguments.
    
    Args:
        funcs: List of functions to benchmark
        *args: Arguments to pass to functions
        **kwargs: Keyword arguments to pass to functions
        
    Returns:
        Dictionary with performance results for each function
    """
    results = {}
    logger = logging.getLogger(__name__)
    
    logger.info(f"🔄 Benchmarking {len(funcs)} functions...")
    
    for func in funcs:
        func_name = func.__name__
        logger.info(f"⏱️  Benchmarking {func_name}...")
        
        start_time = time.time()
        start_memory = _get_memory_usage()
        
        try:
            result = func(*args, **kwargs)
            
            end_time = time.time()
            end_memory = _get_memory_usage()
            
            execution_time = end_time - start_time
            memory_used = end_memory - start_memory
            
            results[func_name] = {
                'result': result,
                'execution_time': execution_time,
                'memory_used': memory_used,
                'success': True
            }
            
            logger.info(f"✅ {func_name}: {execution_time:.4f}s, {memory_used:.2f} MB")
            
        except Exception as e:
            end_time = time.time()
            execution_time = end_time - start_time
            
            results[func_name] = {
                'result': None,
                'execution_time': execution_time,
                'memory_used': 0,
                'success': False,
                'error': str(e)
            }
            
            logger.error(f"❌ {func_name}: {execution_time:.4f}s, Error: {e}")
    
    return results


def _get_memory_usage() -> float:
    """Get current memory usage in MB."""
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024  # Convert to MB
    except ImportError:
        return 0.0


def print_performance_summary(results: Dict[str, Dict[str, Any]]) -> None:
    """
    Print a formatted performance summary.
    
    Args:
        results: Results from benchmark_multiple
    """
    logger = logging.getLogger(__name__)
    
    logger.info("\n" + "="*60)
    logger.info("📊 PERFORMANCE BENCHMARK SUMMARY")
    logger.info("="*60)
    
    successful_funcs = [name for name, data in results.items() if data['success']]
    failed_funcs = [name for name, data in results.items() if not data['success']]
    
    if successful_funcs:
        logger.info(f"✅ Successful functions ({len(successful_funcs)}):")
        for func_name in successful_funcs:
            data = results[func_name]
            logger.info(f"   {func_name}: {data['execution_time']:.4f}s, {data['memory_used']:.2f} MB")
    
    if failed_funcs:
        logger.info(f"❌ Failed functions ({len(failed_funcs)}):")
        for func_name in failed_funcs:
            data = results[func_name]
            logger.info(f"   {func_name}: {data['execution_time']:.4f}s, Error: {data['error']}")
    
    # Calculate totals
    total_time = sum(data['execution_time'] for data in results.values())
    total_memory = sum(data['memory_used'] for data in results.values())
    
    logger.info(f"\n📈 TOTALS:")
    logger.info(f"   Total execution time: {total_time:.4f}s")
    logger.info(f"   Total memory usage: {total_memory:.2f} MB")
    logger.info(f"   Average time per function: {total_time/len(results):.4f}s")
    
    logger.info("="*60)


def benchmark_pipeline_stage(stage_name: str):
    """
    Decorator for benchmarking pipeline stages.
    
    Args:
        stage_name: Name of the pipeline stage
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = logging.getLogger(__name__)
            
            start_time = time.time()
            logger.info(f"🔄 Pipeline Stage: {stage_name} - Starting...")
            
            try:
                result = func(*args, **kwargs)
                
                end_time = time.time()
                execution_time = end_time - start_time
                
                logger.info(f"✅ Pipeline Stage: {stage_name} - Completed in {execution_time:.4f}s")
                
                return result
                
            except Exception as e:
                end_time = time.time()
                execution_time = end_time - start_time
                
                logger.error(f"❌ Pipeline Stage: {stage_name} - Failed after {execution_time:.4f}s: {e}")
                raise
                
        return wrapper
    return decorator
