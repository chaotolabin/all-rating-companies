"""
K-Means clustering implementation.
"""

import numpy as np
from typing import Tuple, List, Optional
from sklearn.cluster import KMeans as SklearnKMeans
from .interface_cluster import ClusterInterface
from ..utils.boundaries import Boundaries


class KMeans(ClusterInterface):
    """K-Means clustering algorithm implementation."""
    
    def __init__(self, random_state: int = 42):
        """Initialize K-Means algorithm."""
        self.random_state = random_state
        self.model = None
    
    def cluster(self, X: np.ndarray, k: Optional[int] = None, *, eps: Optional[float] = None, min_samples: Optional[int] = None, bandwidth: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform K-Means clustering.
        
        Args:
            X: Input data as numpy array (1D or 2D)
            k: Number of clusters (default: 8)
            
        Returns:
            Tuple of (labels, centers)
        """
        # Ensure X is 2D for sklearn
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        n_samples = X.shape[0]
        if k is None:
            k = 8
        
        # Handle case where k > number of data points
        if k > n_samples:
            if n_samples == 0:
                # No data case
                labels = np.array([])
                centers = np.array([]).reshape(0, X.shape[1])
                return labels, centers
            else:
                # Each data point becomes its own cluster center
                # Create k centers by duplicating and varying existing points
                centers = []
                
                # Use existing data points as centers
                for i in range(n_samples):
                    centers.append(X[i])
                
                # Create additional centers by adding small variations to existing points
                for i in range(n_samples, k):
                    base_idx = i % n_samples
                    variation = np.random.normal(0, 0.1, X.shape[1])
                    new_center = X[base_idx] + variation
                    centers.append(new_center)
                
                centers = np.array(centers)
                # Each data point gets assigned to its corresponding cluster (0 to n_samples-1)
                labels = np.arange(n_samples)
        else:
            # Normal case: k <= number of data points
            self.model = SklearnKMeans(
                n_clusters=k, 
                random_state=self.random_state,
                n_init=10
            )
            
            labels = self.model.fit_predict(X)
            centers = self.model.cluster_centers_
        
        return labels, centers
    
    def compute_boundaries(self, X: np.ndarray, labels: np.ndarray, 
                          centers: np.ndarray, k: int = 8, mode: str = "high_good") -> List[Tuple[float, float]]:
        """
        Compute boundaries for each cluster.
        
        Args:
            X: Input data as numpy array
            labels: Cluster labels for each data point
            centers: Coordinates of cluster centers
            k: Number of clusters (default: 8)
            
        Returns:
            List of tuples representing boundaries for each cluster
        """
        # Use Boundaries utility to compute boundaries based on centers
        return Boundaries.compute(centers.flatten(), labels, k, mode)
