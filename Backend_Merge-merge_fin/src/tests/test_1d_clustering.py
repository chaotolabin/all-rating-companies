"""
Test clustering algorithms with 1D data to create 8 clusters.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.tiering.strategies import KMeans, DBSCAN, MeanShift, ClusterAlgorithm


def create_1d_test_data(n_samples: int = 100) -> np.ndarray:
    """Create 1D test data with clear clusters."""
    np.random.seed(42)
    
    # Create 8 distinct clusters in 1D space
    clusters = []
    for i in range(8):
        # Each cluster has different mean and some variance
        cluster_data = np.random.normal(i * 10, 1.0, n_samples // 8)
        clusters.append(cluster_data)
    
    # Combine all clusters
    X = np.concatenate(clusters)
    np.random.shuffle(X)  # Shuffle to mix clusters
    
    return X


def test_kmeans_1d():
    """Test K-Means with 1D data for 8 clusters."""
    print("🚀 TESTING K-MEANS WITH 1D DATA (8 CLUSTERS)")
    print("=" * 60)
    
    # Create 1D test data
    X = create_1d_test_data(80)  # 80 samples for 8 clusters
    print(f"📊 Input data shape: {X.shape}")
    print(f"📊 Data range: {X.min():.2f} to {X.max():.2f}")
    print(f"📊 Data samples: {X[:10]}...")
    
    # Test K-Means
    kmeans = KMeans(random_state=42)
    
    # Test cluster method
    print("\n🔄 Testing cluster() method:")
    labels, centers = kmeans.cluster(X, k=8)
    
    print(f"✅ Labels shape: {labels.shape}")
    print(f"✅ Centers shape: {centers.shape}")
    print(f"✅ Unique labels: {np.unique(labels)}")
    print(f"✅ Number of clusters found: {len(np.unique(labels))}")
    print(f"✅ Centers (1D): {centers.flatten()}")
    
    # Test compute_boundaries method
    print("\n🔄 Testing compute_boundaries() method:")
    boundaries = kmeans.compute_boundaries(X, labels, centers, k=8)
    
    print(f"✅ Boundaries count: {len(boundaries)}")
    for i, boundary in enumerate(boundaries):
        print(f"   Cluster {i}: {boundary}")
    
    # Verify we got 8 clusters
    if len(np.unique(labels)) == 8:
        print("✅ SUCCESS: Got exactly 8 clusters!")
    else:
        print(f"❌ WARNING: Expected 8 clusters, got {len(np.unique(labels))}")
    
    print("✅ K-Means 1D test completed!\n")


def test_kmeans_edge_cases():
    """Test K-Means edge cases with k > number of data points."""
    print("🚀 TESTING K-MEANS EDGE CASES")
    print("=" * 50)
    
    # Test case 1: k > number of data points
    print("\n🔄 Test case 1: k > number of data points")
    X_small = np.array([1, 2, 3, 4, 5])  # 5 data points
    kmeans = KMeans(random_state=42)
    
    labels, centers = kmeans.cluster(X_small, k=8)
    print(f"✅ Input: {X_small.shape[0]} points, k=8")
    print(f"✅ Labels: {labels}")
    print(f"✅ Centers: {centers.flatten()}")
    print(f"✅ Number of clusters: {len(centers)}")
    
    # Test case 2: Single data point
    print("\n🔄 Test case 2: Single data point")
    X_single = np.array([5.0])
    labels, centers = kmeans.cluster(X_single, k=8)
    print(f"✅ Input: {X_single.shape[0]} point, k=8")
    print(f"✅ Labels: {labels}")
    print(f"✅ Centers: {centers.flatten()}")
    print(f"✅ Number of clusters: {len(centers)}")
    
    # Test case 3: Empty data
    print("\n🔄 Test case 3: Empty data")
    X_empty = np.array([])
    labels, centers = kmeans.cluster(X_empty, k=8)
    print(f"✅ Input: {X_empty.shape[0]} points, k=8")
    print(f"✅ Labels: {labels}")
    print(f"✅ Centers: {centers}")
    print(f"✅ Number of clusters: {len(centers)}")
    
    print("✅ K-Means edge cases test completed!\n")


def test_dbscan_1d():
    """Test DBSCAN with 1D data."""
    print("🚀 TESTING DBSCAN WITH 1D DATA")
    print("=" * 50)
    
    # Create 1D test data with clear clusters
    X = create_1d_test_data(80)
    print(f"📊 Input data shape: {X.shape}")
    print(f"📊 Data range: {X.min():.2f} to {X.max():.2f}")
    
    # Test DBSCAN
    dbscan = DBSCAN(eps=2.0, min_samples=3)
    
    # Test cluster method
    print("\n🔄 Testing cluster() method:")
    labels, centers = dbscan.cluster(X, k=8)
    
    print(f"✅ Labels shape: {labels.shape}")
    print(f"✅ Centers shape: {centers.shape}")
    print(f"✅ Unique labels: {np.unique(labels)}")
    print(f"✅ Number of clusters found: {len(np.unique(labels))}")
    print(f"✅ Centers (1D): {centers.flatten()}")
    
    # Test compute_boundaries method
    print("\n🔄 Testing compute_boundaries() method:")
    boundaries = dbscan.compute_boundaries(X, labels, centers, k=8)
    
    print(f"✅ Boundaries count: {len(boundaries)}")
    for i, boundary in enumerate(boundaries):
        print(f"   Cluster {i}: {boundary}")
    
    print("✅ DBSCAN 1D test completed!\n")


def test_meanshift_1d():
    """Test Mean Shift with 1D data."""
    print("🚀 TESTING MEAN SHIFT WITH 1D DATA")
    print("=" * 50)
    
    # Create 1D test data with clear clusters
    X = create_1d_test_data(80)
    print(f"📊 Input data shape: {X.shape}")
    print(f"📊 Data range: {X.min():.2f} to {X.max():.2f}")
    
    # Test Mean Shift
    meanshift = MeanShift()
    
    # Test cluster method
    print("\n🔄 Testing cluster() method:")
    labels, centers = meanshift.cluster(X, k=8)
    
    print(f"✅ Labels shape: {labels.shape}")
    print(f"✅ Centers shape: {centers.shape}")
    print(f"✅ Unique labels: {np.unique(labels)}")
    print(f"✅ Number of clusters found: {len(np.unique(labels))}")
    print(f"✅ Centers (1D): {centers.flatten()}")
    
    # Test compute_boundaries method
    print("\n🔄 Testing compute_boundaries() method:")
    boundaries = meanshift.compute_boundaries(X, labels, centers, k=8)
    
    print(f"✅ Boundaries count: {len(boundaries)}")
    for i, boundary in enumerate(boundaries):
        print(f"   Cluster {i}: {boundary}")
    
    print("✅ Mean Shift 1D test completed!\n")


def test_cluster_algorithm_1d():
    """Test ClusterAlgorithm with 1D data."""
    print("🚀 TESTING CLUSTER ALGORITHM WITH 1D DATA")
    print("=" * 60)
    
    # Create 1D test data
    X = create_1d_test_data(80)
    print(f"📊 Input data shape: {X.shape}")
    
    # Test different algorithms
    algorithms = ["kmeans", "dbscan", "meanshift"]
    
    for algo_name in algorithms:
        print(f"\n🔄 Testing {algo_name.upper()} via ClusterAlgorithm:")
        
        # Create cluster algorithm
        cluster_algo = ClusterAlgorithm(algorithm=algo_name)
        print(f"✅ Algorithm set: {cluster_algo.get_algorithm_name()}")
        
        # Test cluster method
        labels, centers = cluster_algo.cluster(X, k=8)
        print(f"✅ Labels shape: {labels.shape}")
        print(f"✅ Centers shape: {centers.shape}")
        print(f"✅ Unique labels: {np.unique(labels)}")
        print(f"✅ Number of clusters: {len(np.unique(labels))}")
        
        # Test compute_boundaries method
        boundaries = cluster_algo.compute_boundaries(X, labels, centers, k=8)
        print(f"✅ Boundaries count: {len(boundaries)}")
    
    print("✅ ClusterAlgorithm 1D test completed!\n")


def test_all_algorithms_1d():
    """Test all clustering algorithms with 1D data."""
    print("🎯 TESTING ALL ALGORITHMS WITH 1D DATA")
    print("=" * 60)
    
    # Create comprehensive 1D test data
    X = create_1d_test_data(100)
    print(f"📊 Test data shape: {X.shape}")
    print(f"📊 Data range: {X.min():.2f} to {X.max():.2f}")
    
    # Test all algorithms
    algorithms = [
        ("K-Means", KMeans(random_state=42)),
        ("DBSCAN", DBSCAN(eps=2.0, min_samples=3)),
        ("Mean Shift", MeanShift())
    ]
    
    for name, algorithm in algorithms:
        print(f"\n🔄 Testing {name}:")
        
        # Test cluster method
        labels, centers = algorithm.cluster(X, k=8)
        print(f"✅ Labels: {len(np.unique(labels))} clusters")
        print(f"✅ Centers: {centers.shape}")
        
        # Test compute_boundaries method
        boundaries = algorithm.compute_boundaries(X, labels, centers, k=8)
        print(f"✅ Boundaries: {len(boundaries)} computed")
        
        # Show some results
        if len(centers) > 0:
            print(f"✅ First center: {centers[0]}")
        if len(boundaries) > 0:
            print(f"✅ First boundary: {boundaries[0]}")
    
    print("\n🎉 ALL 1D CLUSTERING ALGORITHMS TEST COMPLETED!")


if __name__ == "__main__":
    test_kmeans_1d()
    test_kmeans_edge_cases()
    test_dbscan_1d()
    test_meanshift_1d()
    test_cluster_algorithm_1d()
    test_all_algorithms_1d()
