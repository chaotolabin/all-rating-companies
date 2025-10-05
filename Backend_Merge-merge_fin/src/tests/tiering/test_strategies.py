import numpy as np

from src.core.tiering.strategies.kmeans_strategy import KMeansStrategy
from src.core.tiering.strategies.dbscan_strategy import DBSCANStrategy
from src.core.tiering.strategies.meanshift_strategy import MeanShiftStrategy


def _assert_tiers(tiers):
    assert isinstance(tiers, list)
    if len(tiers) == 0:
        return
    for t in tiers:
        assert set(t.__dict__.keys()) == {"tier", "count", "range"}


def test_kmeans_strategy_basic():
    values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
    print(f"Input values: {values}")
    print(f"Mode: low_good, k: 4")
    strat = KMeansStrategy(n_clusters=4, random_state=1)
    tiers = strat.compute_tiers_with_outlier_reassignment(values, mode="low_good", k=4)
    print(f"Output tiers: {[(t.tier, t.count, t.range) for t in tiers]}")
    _assert_tiers(tiers)


def test_dbscan_strategy_basic():
    values = np.concatenate([np.random.normal(0, 0.1, 50), np.random.normal(3, 0.1, 50)])
    print(f"Input values (first 10): {values[:10]}")
    print(f"Mode: high_good, k: 8, eps: 0.3, min_samples: 5")
    strat = DBSCANStrategy(eps=0.3, min_samples=5)
    tiers = strat.compute_tiers(values, mode="high_good", k=8)
    print(f"Output tiers: {[(t.tier, t.count, t.range) for t in tiers]}")
    _assert_tiers(tiers)


def test_meanshift_strategy_basic():
    values = np.concatenate([np.random.normal(0, 0.1, 40), np.random.normal(2, 0.1, 40)])
    print(f"Input values (first 10): {values[:10]}")
    print(f"Mode: high_good, k: 8")
    strat = MeanShiftStrategy()
    tiers = strat.compute_tiers(values, mode="high_good", k=8)
    print(f"Output tiers: {[(t.tier, t.count, t.range) for t in tiers]}")
    _assert_tiers(tiers)


