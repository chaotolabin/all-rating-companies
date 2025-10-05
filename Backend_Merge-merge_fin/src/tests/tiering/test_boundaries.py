import numpy as np
from src.core.tiering.utils.boundaries import Boundaries


def test_boundaries_compute_simple():
    X = np.array([1, 2, 3, 4, 5, 6]).astype(float)
    labels = np.array([0, 0, 1, 1, 2, 2])
    print(f"Input X: {X}")
    print(f"Input labels: {labels}")
    print(f"Mode: high_good")
    ranges = Boundaries.compute(X, labels, 3, mode="low_good")
    print(f"Output ranges: {ranges}")
    assert len(ranges) == 3
    assert isinstance(ranges[0], tuple)


