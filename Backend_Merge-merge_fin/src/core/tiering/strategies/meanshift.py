"""
Mean Shift clustering implementation.
"""

import numpy as np
from typing import Tuple, List, Optional
from sklearn.cluster import MeanShift as SklearnMeanShift
from .interface_cluster import ClusterInterface
from ..utils.boundaries import Boundaries


class MeanShift(ClusterInterface):
    """Mean Shift clustering algorithm implementation."""
    
    def __init__(self, bandwidth: float = 3.0):
        """Initialize Mean Shift algorithm."""
        self.bandwidth = bandwidth
        self.model = None
    
    def cluster(self, X: np.ndarray, k: Optional[int] = None, *, eps: Optional[float] = None, min_samples: Optional[int] = None, bandwidth: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform Mean Shift clustering.
        
        Args:
            X: Input data as numpy array (1D or 2D)
            k: Number of clusters (ignored for MeanShift, kept for interface compatibility)
            
        Returns:
            Tuple of (labels, centers)
        """
        # Ensure X is 2D for sklearn
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Handle empty data
        if X.shape[0] == 0:
            return np.array([]), np.array([]).reshape(0, X.shape[1])
        
        # Initialize and fit Mean Shift
        if bandwidth is not None:
            self.bandwidth = float(bandwidth)
        self.model = SklearnMeanShift(bandwidth=self.bandwidth)
        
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
            k: Number of clusters (ignored for MeanShift)
            
        Returns:
            List of tuples representing boundaries for each cluster
        """
        # Use Boundaries utility to compute boundaries based on centers
        return Boundaries.compute(centers.flatten(), labels, k, mode)
