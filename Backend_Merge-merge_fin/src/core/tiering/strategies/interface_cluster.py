"""
Interface for clustering algorithms.
Defines the contract that all clustering algorithms must implement.
"""

from abc import ABC, abstractmethod
from typing import Tuple, List, Optional
import numpy as np


class ClusterInterface(ABC):
    """Interface for clustering algorithms."""
    
    @abstractmethod
    def cluster(self, X: np.ndarray, k: Optional[int] = None, *, eps: Optional[float] = None, min_samples: Optional[int] = None, bandwidth: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform clustering on the input data.
        
        Args:
            X: Input data as numpy array
            k: Optional number of clusters (used by KMeans)
            eps: Optional epsilon (DBSCAN)
            min_samples: Optional min_samples (DBSCAN)
            bandwidth: Optional bandwidth (MeanShift)
            
        Returns:
            Tuple of (labels, centers) where:
            - labels: Cluster labels for each data point
            - centers: Coordinates of cluster centers
        """
        pass
    
    @abstractmethod
    def compute_boundaries(self, X: np.ndarray, labels: np.ndarray,
                          centers: np.ndarray, k: int = 8, mode: str = "high_good") -> List[Tuple[float, float]]:
        """
        Compute boundaries for each cluster based on centers.
        
        Args:
            X: Input data as numpy array
            labels: Cluster labels for each data point
            centers: Coordinates of cluster centers
            k: Number of clusters (default: 8)
            
        Returns:
            List of tuples representing boundaries for each cluster
        """
        pass
