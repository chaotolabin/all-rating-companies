import numpy as np
from typing import List, Tuple
import warnings

class Boundaries:
    """Utility for computing tier boundaries."""

    @staticmethod
    def compute(centers: np.ndarray, labels: np.ndarray, k: int, mode: str) -> List[Tuple[float | str, float | str]]:
        """
        Compute boundaries for clusters based on centers.
        
        Args:
            centers: Cluster centers (sorted by value)
            labels: Cluster labels
            k: Expected number of clusters
            mode: "high_good" or "low_good"
            
        Returns:
            List of boundary ranges for each cluster
        """
        # Check if we have enough clusters
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)
        
        if n_clusters < k:
            warnings.warn(f"Expected {k} clusters but only found {n_clusters}. Returning empty boundaries.")
            return []
        
        if n_clusters == 0:
            warnings.warn("No clusters found. Returning empty boundaries.")
            return []
        
        # Sort centers by value (ascending order)
        sorted_centers = np.sort(centers)

        # Handle single-cluster case: entire range belongs to that cluster
        if len(sorted_centers) == 1:
            return [("-inf", "inf")]
        
        # Compute boundaries between consecutive centers
        boundaries = []
        for i in range(len(sorted_centers) - 1):
            boundary = (sorted_centers[i] + sorted_centers[i + 1]) / 2.0
            boundaries.append(boundary)
        
        # Create ranges for each cluster
        ranges = []
        for i in range(len(sorted_centers)):
            if mode == "high_good":
                # Higher values are better (T8 = best, T1 = worst)
                if i == 0:
                    # Worst cluster: from negative infinity to first boundary
                    ranges.append(("-inf", boundaries[0]))
                elif i == len(sorted_centers) - 1:
                    # Best cluster: from last boundary to infinity
                    ranges.append((boundaries[-1], "inf"))
                else:
                    # Middle clusters: between boundaries
                    ranges.append((boundaries[i-1], boundaries[i]))
            else:
                # Lower values are better (T1 = best, T8 = worst)
                if i == 0:
                    # Best cluster: from negative infinity to first boundary
                    ranges.append(("-inf", boundaries[0]))
                elif i == len(sorted_centers) - 1:
                    # Worst cluster: from last boundary to infinity
                    ranges.append((boundaries[-1], "inf"))
                else:
                    # Middle clusters: between boundaries
                    ranges.append((boundaries[i-1], boundaries[i]))
        
        return ranges
