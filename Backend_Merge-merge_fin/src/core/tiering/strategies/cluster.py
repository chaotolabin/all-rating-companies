"""
Cluster algorithm factory and strategy pattern implementation.
"""

from typing import Union, Literal, Optional
import numpy as np
from .interface_cluster import ClusterInterface
from .kmeans import KMeans
from .dbscan import DBSCAN
from .meanshift import MeanShift

AlgorithmType = Literal["kmeans", "dbscan", "meanshift"]


class ClusterAlgorithm:
    """Strategy pattern implementation for clustering algorithms."""
    
    def __init__(self, algorithm: AlgorithmType = "kmeans", *, eps: Optional[float] = None, min_samples: Optional[int] = None, bandwidth: Optional[float] = None):
        """
        Initialize cluster algorithm.
        
        Args:
            algorithm: Type of clustering algorithm to use
        """
        self.algorithm = algorithm
        self._strategy = self._create_strategy(algorithm, eps=eps, min_samples=min_samples, bandwidth=bandwidth)
    
    def _create_strategy(self, algorithm: AlgorithmType, *, eps: Optional[float] = None, min_samples: Optional[int] = None, bandwidth: Optional[float] = None) -> ClusterInterface:
        """Create clustering strategy based on algorithm type."""
        if algorithm == "kmeans":
            return KMeans()
        elif algorithm == "dbscan":
            return DBSCAN(eps=eps if eps is not None else 0.1, min_samples=min_samples if min_samples is not None else 1)
        elif algorithm == "meanshift":
            return MeanShift(bandwidth=bandwidth if bandwidth is not None else 3.0)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
    
    def set_cluster_algorithm(self, algorithm: AlgorithmType, *, eps: Optional[float] = None, min_samples: Optional[int] = None, bandwidth: Optional[float] = None) -> None:
        """
        Set the clustering algorithm to use.
        
        Args:
            algorithm: Type of clustering algorithm
        """
        self.algorithm = algorithm
        self._strategy = self._create_strategy(algorithm, eps=eps, min_samples=min_samples, bandwidth=bandwidth)
    
    def cluster(self, X: np.ndarray, k: Optional[int] = None, *, eps: Optional[float] = None, min_samples: Optional[int] = None, bandwidth: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Perform clustering using the selected algorithm.
        
        Args:
            X: Input data as numpy array
            k: Number of clusters (default: 8)
            
        Returns:
            Tuple of (labels, centers)
        """
        return self._strategy.cluster(X, k, eps=eps, min_samples=min_samples, bandwidth=bandwidth)
    
    def compute_boundaries(self, X: np.ndarray, labels: np.ndarray, 
                          centers: np.ndarray, k: int = 8, mode: str = "high_good") -> list[tuple[float, float]]:
        """
        Compute boundaries for clusters.
        
        Args:
            X: Input data as numpy array
            labels: Cluster labels for each data point
            centers: Coordinates of cluster centers
            k: Number of clusters (default: 8)
            
        Returns:
            List of tuples representing boundaries for each cluster
        """
        return self._strategy.compute_boundaries(X, labels, centers, k, mode)
    
    def get_algorithm_name(self) -> str:
        """Get the name of the current algorithm."""
        return self.algorithm
