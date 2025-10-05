from pathlib import Path
import pandas as pd
import numpy as np

from src.core.tiering.services.tiers_service import TiersService


def _make_tmp_sector(tmp_path: Path, name: str, with_cluster: bool = True):
    df = pd.DataFrame({
        "STD_RTD97": np.linspace(1, 100, 100),
        "STD_RTD74": np.linspace(10, 20, 100),
        "STD_RTD71": np.linspace(0.1, 0.9, 100),
        "STD_RTD72": np.linspace(5, 50, 100),
    })
    if with_cluster:
        df["cluster_label"] = np.random.choice([0, 1], size=len(df))
    path = tmp_path / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def test_compute_tiers_sector(tmp_path):
    _make_tmp_sector(tmp_path, "A")
    svc = TiersService()
    print(f"Input: sector=A, indicator=STD_RTD97, k=4")
    out = svc.compute_tiers_sector(tmp_path, "A", "STD_RTD97", k=4)
    print(f"Output: {out}")
    assert out["indicator"] == "STD_RTD97"
    assert out["sector"] == "A"
    assert len(out["tiers"]) > 0


def test_compute_tiers_sector_with_cluster(tmp_path):
    _make_tmp_sector(tmp_path, "G", with_cluster=True)
    svc = TiersService()
    print(f"Input: sector=G, indicator=STD_RTD97, group_label=1, k=4")
    out = svc.compute_tiers_sector(tmp_path, "G", "STD_RTD97", k=4, group_label=1)
    print(f"Output: {out}")
    assert out["indicator"] == "STD_RTD97"
    assert out["sector"] == "G"


def test_compute_tiers_all_cache(tmp_path):
    _make_tmp_sector(tmp_path, "E")
    svc = TiersService()
    print(f"Input: indicator=STD_RTD97, k=4 (first call)")
    out1 = svc.compute_tiers_all(tmp_path, "STD_RTD97", k=4)
    print(f"Output 1: {out1}")
    print(f"Input: indicator=STD_RTD97, k=4 (second call - should use cache)")
    out2 = svc.compute_tiers_all(tmp_path, "STD_RTD97", k=4)
    print(f"Output 2: {out2}")
    print(f"Cache working: {out1 == out2}")
    assert out1 == out2


def test_compute_tiers_sector_grouped(tmp_path):
    _make_tmp_sector(tmp_path, "M")
    svc = TiersService()
    indicators_spec = [["STD_RTD97", "STD_RTD74"], "STD_RTD97"]
    print(f"Input: sectors=['D'], indicators_spec={indicators_spec}, labels=[0, 1], k=4")
    res = svc.compute_tiers_sector_grouped(tmp_path, sectors=["M"], indicators_spec=indicators_spec, labels=[0, 1], k=4)
    print(f"Output: {res}")
    assert "M" in res
    assert len(res["M"]) >= 1


def test_compute_tiers_all_nested_indicators(tmp_path):
    """Test compute_tiers_all with nested indicators list"""
    _make_tmp_sector(tmp_path, "E")
    svc = TiersService()
    indicators_spec = ["STD_RTD97", ["STD_RTD97", "STD_RTD74"], ["STD_RTD97", "STD_RTD74","STD_RTD71","STD_RTD72"]]
    print(f"Input: indicators_spec={indicators_spec}, k=4")
    res = svc.compute_tiers_all(tmp_path, indicators_spec, k=4)
    print(f"Output: {res}")
    assert isinstance(res, dict)
    assert len(res) >= 1


def test_compute_tiers_sector_nested_indicators(tmp_path):
    """Test compute_tiers_sector with nested indicators list"""
    _make_tmp_sector(tmp_path, "F")
    svc = TiersService()
    indicators_spec = ["STD_RTD97", ["STD_RTD97", "STD_RTD74","STD_RTD71","STD_RTD72"]]
    print(f"Input: sector=F, indicators_spec={indicators_spec}, k=4")
    res = svc.compute_tiers_sector(tmp_path, "F", indicators_spec, k=4)
    print(f"Output: {res}")
    assert isinstance(res, dict)
    assert len(res) >= 1


