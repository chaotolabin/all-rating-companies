"""
Test fixed boundaries logic and edge cases.
"""

import sys
from pathlib import Path
import numpy as np
import warnings

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.utils.boundaries import Boundaries
from src.core.tiering.strategies import KMeans, DBSCAN, MeanShift


def test_boundaries_fix():
    """Test fixed boundaries logic."""
    print("🚀 TESTING FIXED BOUNDARIES LOGIC")
    print("=" * 50)
    
    # Test case 1: Normal case with 8 clusters
    print("\n🔄 Test case 1: Normal case with 8 clusters")
    X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])
    
    boundaries = Boundaries.compute(X, labels, k=8, mode="high_good")
    print(f"✅ Input: {len(X)} points, {len(np.unique(labels))} clusters")
    print(f"✅ Boundaries: {len(boundaries)}")
    for i, boundary in enumerate(boundaries):
        print(f"   Cluster {i}: {boundary}")
    
    # Test case 2: Fewer clusters than expected
    print("\n🔄 Test case 2: Fewer clusters than expected")
    X = np.array([1, 2, 3, 4, 5, 6])
    labels = np.array([0, 0, 1, 1, 2, 2])  # Only 3 clusters
    
    with warnings.catch_warnings(record=True) as w:
        boundaries = Boundaries.compute(X, labels, k=8, mode="high_good")
        print(f"✅ Input: {len(X)} points, {len(np.unique(labels))} clusters")
        print(f"✅ Boundaries: {len(boundaries)}")
        print(f"✅ Warning: {w[0].message if w else 'No warning'}")
    
    # Test case 3: No clusters
    print("\n🔄 Test case 3: No clusters")
    X = np.array([])
    labels = np.array([])
    
    with warnings.catch_warnings(record=True) as w:
        boundaries = Boundaries.compute(X, labels, k=8, mode="high_good")
        print(f"✅ Input: {len(X)} points, {len(np.unique(labels))} clusters")
        print(f"✅ Boundaries: {len(boundaries)}")
        print(f"✅ Warning: {w[0].message if w else 'No warning'}")
    
    print("✅ Boundaries fix test completed!\n")


def test_kmeans_edge_cases():
    """Test K-Means edge cases with fixed logic."""
    print("🚀 TESTING K-MEANS EDGE CASES")
    print("=" * 50)
    
    # Test case 1: k > number of data points
    print("\n🔄 Test case 1: k > number of data points")
    X = np.array([1, 2, 3, 4, 5])  # 5 data points
    kmeans = KMeans(random_state=42)
    
    labels, centers = kmeans.cluster(X, k=8)
    print(f"✅ Input: {X.shape[0]} points, k=8")
    print(f"✅ Labels: {labels}")
    print(f"✅ Centers: {centers.flatten()}")
    print(f"✅ Number of clusters: {len(centers)}")
    
    # Test boundaries with this case
    boundaries = kmeans.compute_boundaries(X, labels, centers, k=8)
    print(f"✅ Boundaries: {len(boundaries)}")
    
    # Test case 2: Single data point
    print("\n🔄 Test case 2: Single data point")
    X_single = np.array([5.0])
    labels, centers = kmeans.cluster(X_single, k=8)
    print(f"✅ Input: {X_single.shape[0]} point, k=8")
    print(f"✅ Labels: {labels}")
    print(f"✅ Centers: {centers.flatten()}")
    print(f"✅ Number of clusters: {len(centers)}")
    
    # Test boundaries with this case
    boundaries = kmeans.compute_boundaries(X_single, labels, centers, k=8)
    print(f"✅ Boundaries: {len(boundaries)}")
    
    # Test case 3: Empty data
    print("\n🔄 Test case 3: Empty data")
    X_empty = np.array([])
    labels, centers = kmeans.cluster(X_empty, k=8)
    print(f"✅ Input: {X_empty.shape[0]} points, k=8")
    print(f"✅ Labels: {labels}")
    print(f"✅ Centers: {centers}")
    print(f"✅ Number of clusters: {len(centers)}")
    
    # Test boundaries with this case
    boundaries = kmeans.compute_boundaries(X_empty, labels, centers, k=8)
    print(f"✅ Boundaries: {len(boundaries)}")
    
    print("✅ K-Means edge cases test completed!\n")


def test_clustering_with_few_clusters():
    """Test clustering when algorithms return fewer clusters than expected."""
    print("🚀 TESTING CLUSTERING WITH FEW CLUSTERS")
    print("=" * 60)
    
    # Create test data
    X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    
    # Test DBSCAN (might return fewer clusters)
    print("\n🔄 Testing DBSCAN with strict parameters")
    dbscan = DBSCAN(eps=0.5, min_samples=5)  # Strict parameters
    labels, centers = dbscan.cluster(X, k=8)
    
    print(f"✅ Input: {len(X)} points, k=8")
    print(f"✅ Labels: {labels}")
    print(f"✅ Centers: {centers.flatten()}")
    print(f"✅ Number of clusters: {len(centers)}")
    
    # Test boundaries - should return empty if fewer clusters
    with warnings.catch_warnings(record=True) as w:
        boundaries = dbscan.compute_boundaries(X, labels, centers, k=8)
        print(f"✅ Boundaries: {len(boundaries)}")
        if w:
            print(f"✅ Warning: {w[0].message}")
    
    # Test Mean Shift (might return fewer clusters)
    print("\n🔄 Testing Mean Shift")
    meanshift = MeanShift()
    labels, centers = meanshift.cluster(X, k=8)
    
    print(f"✅ Input: {len(X)} points, k=8")
    print(f"✅ Labels: {labels}")
    print(f"✅ Centers: {centers.flatten()}")
    print(f"✅ Number of clusters: {len(centers)}")
    
    # Test boundaries - should return empty if fewer clusters
    with warnings.catch_warnings(record=True) as w:
        boundaries = meanshift.compute_boundaries(X, labels, centers, k=8)
        print(f"✅ Boundaries: {len(boundaries)}")
        if w:
            print(f"✅ Warning: {w[0].message}")
    
    print("✅ Clustering with few clusters test completed!\n")


def test_boundaries_mode():
    """Test boundaries with different modes."""
    print("🚀 TESTING BOUNDARIES MODES")
    print("=" * 50)
    
    # Create test data with clear clusters
    X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    
    print(f"📊 Test data: {X}")
    print(f"📊 Labels: {labels}")
    print(f"📊 Clusters: {np.unique(labels)}")
    
    # Test high_good mode
    print("\n🔄 Testing high_good mode")
    boundaries_high = Boundaries.compute(X, labels, k=4, mode="high_good")
    print(f"✅ Boundaries (high_good): {len(boundaries_high)}")
    for i, boundary in enumerate(boundaries_high):
        print(f"   Cluster {i}: {boundary}")
    
    # Test low_good mode
    print("\n🔄 Testing low_good mode")
    boundaries_low = Boundaries.compute(X, labels, k=4, mode="low_good")
    print(f"✅ Boundaries (low_good): {len(boundaries_low)}")
    for i, boundary in enumerate(boundaries_low):
        print(f"   Cluster {i}: {boundary}")
    
    print("✅ Boundaries modes test completed!\n")


if __name__ == "__main__":
    test_boundaries_fix()
    test_kmeans_edge_cases()
    test_clustering_with_few_clusters()
    test_boundaries_mode()
