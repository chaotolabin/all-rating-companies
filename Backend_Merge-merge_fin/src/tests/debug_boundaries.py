"""
Debug test for boundaries computation.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tempfile
import os
import pytest

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.strategies.kmeans import KMeans
from src.core.tiering.utils.boundaries import Boundaries


def test_debug_boundaries():
    """Debug boundaries computation."""
    print("\n=== DEBUG: Boundaries Computation ===")
    
    # Create test data
    np.random.seed(42)
    test_data = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 
                         5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0])
    
    print(f"INPUT - Test data: {test_data}")
    print(f"INPUT - Data shape: {test_data.shape}")
    
    # Test K-means clustering
    kmeans = KMeans(random_state=42)
    labels, centers = kmeans.cluster(test_data, k=8)
    
    print(f"OUTPUT - Labels: {labels}")
    print(f"OUTPUT - Centers: {centers}")
    print(f"OUTPUT - Unique labels: {np.unique(labels)}")
    print(f"OUTPUT - Number of unique labels: {len(np.unique(labels))}")
    
    # Test boundaries computation
    boundaries = Boundaries.compute(centers.flatten(), labels, 8, "high_good")
    
    print(f"OUTPUT - Boundaries: {boundaries}")
    print(f"OUTPUT - Boundaries count: {len(boundaries)}")
    
    # Expected boundaries should be based on centers
    sorted_centers = np.sort(centers.flatten())
    print(f"OUTPUT - Sorted centers: {sorted_centers}")
    
    # Calculate expected boundaries manually
    expected_boundaries = []
    for i in range(len(sorted_centers) - 1):
        boundary = (sorted_centers[i] + sorted_centers[i + 1]) / 2.0
        expected_boundaries.append(boundary)
    
    print(f"OUTPUT - Expected boundaries: {expected_boundaries}")
    
    # Expected ranges for high_good mode
    expected_ranges = []
    for i in range(len(sorted_centers)):
        if i == 0:
            expected_ranges.append(("-inf", expected_boundaries[0]))
        elif i == len(sorted_centers) - 1:
            expected_ranges.append((expected_boundaries[-1], "inf"))
        else:
            expected_ranges.append((expected_boundaries[i-1], expected_boundaries[i]))
    
    print(f"OUTPUT - Expected ranges: {expected_ranges}")
    
    # Assertions
    assert len(np.unique(labels)) == 8, f"Expected 8 clusters, got {len(np.unique(labels))}"
    assert len(boundaries) == 8, f"Expected 8 boundaries, got {len(boundaries)}"


if __name__ == "__main__":
    test_debug_boundaries()
