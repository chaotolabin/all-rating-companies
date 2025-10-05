"""
DBSCAN clustering implementation.
"""

import numpy as np
from typing import Tuple, List, Optional
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from .interface_cluster import ClusterInterface
from ..utils.boundaries import Boundaries


class DBSCAN(ClusterInterface):
    """DBSCAN clustering algorithm implementation."""
    
    def __init__(self, eps: float = 0.1, min_samples: int = 1):
        """Initialize DBSCAN algorithm."""
        self.eps = eps
        self.min_samples = min_samples
        self.model = None
    
    def cluster(self, X: np.ndarray, k: Optional[int] = None, *, eps: Optional[float] = None, min_samples: Optional[int] = None, bandwidth: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform DBSCAN clustering.
        
        Args:
            X: Input data as numpy array (1D or 2D)
            k: Number of clusters (ignored for DBSCAN, kept for interface compatibility)
            
        Returns:
            Tuple of (labels, centers)
        """
        # Ensure X is 2D for sklearn
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Handle empty data
        if X.shape[0] == 0:
            return np.array([]), np.array([]).reshape(0, X.shape[1])
        
        # Initialize and fit DBSCAN
        if eps is not None:
            self.eps = float(eps)
        if min_samples is not None:
            self.min_samples = int(min_samples)
        self.model = SklearnDBSCAN(eps=self.eps, min_samples=self.min_samples)
        
        labels = self.model.fit_predict(X)
        
        # Compute centers for each cluster
        centers = self._compute_centers(X, labels)
        
        return labels, centers
    
    def _compute_centers(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Compute centers for each cluster."""
        unique_labels = np.unique(labels)
        centers = []
        
        for label in unique_labels:
            if label == -1:  # Skip noise points
                continue
            cluster_points = X[labels == label]
            center = np.mean(cluster_points, axis=0)
            centers.append(center)
        
        return np.array(centers) if centers else np.array([]).reshape(0, X.shape[1])
    
    def compute_boundaries(self, X: np.ndarray, labels: np.ndarray, 
                          centers: np.ndarray, k: int = 8, mode: str = "high_good") -> List[Tuple[float, float]]:
        """
        Compute boundaries for each cluster.
        
        Args:
            X: Input data as numpy array
            labels: Cluster labels for each data point
            centers: Coordinates of cluster centers
            k: Number of clusters (ignored for DBSCAN)
            
        Returns:
            List of tuples representing boundaries for each cluster
        """
        # Ensure X is 2D
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Use Boundaries utility to compute boundaries based on centers
        return Boundaries.compute(centers.flatten(), labels, k, mode)
