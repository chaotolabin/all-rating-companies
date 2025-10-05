import numpy as np

from src.core.clustering.service.kmeans_service import kmeans


def test_kmeans_two_blobs():
    rng = np.random.default_rng(1)
    A = rng.normal(loc=-3.0, scale=0.5, size=(20, 3))
    B = rng.normal(loc=3.0, scale=0.5, size=(20, 3))
    X = np.vstack([A, B])
    res = kmeans.kmeans(X, 2, n_init=3, random_state=2)
    assert res is not None
    labels = res["labels"]
    assert labels.shape[0] == X.shape[0]
    # roughly half in each cluster
    unique, counts = np.unique(labels, return_counts=True)
    assert counts.sum() == X.shape[0]
    assert len(unique) == 2
