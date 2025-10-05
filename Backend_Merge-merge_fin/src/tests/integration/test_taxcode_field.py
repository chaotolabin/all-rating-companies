import os
from pathlib import Path
import pandas as pd
import numpy as np

from src.core.tiering.utils.persistent_cache import PersistentCache
from src.core.tiering.services.tiers import compute_tiers_sector


def _pick_numeric_indicators(df: pd.DataFrame, max_cols: int = 2):
    exclude = {"taxcode", "sector_unique_id", "yearreport", "cluster_label", "length_report", "score"}
    numeric_cols = [c for c in df.columns if c not in exclude and np.issubdtype(df[c].dtype, np.number)]
    return numeric_cols[:max_cols] if numeric_cols else []


def test_taxcode_preserved_in_cache_and_tiers(tmp_path: Path = None):
    # 1) Clear preprocessed cache to force rebuild with new CSV reader behavior
    cache = PersistentCache()
    cache.clear()

    # 2) Load sector raw data to choose indicators
    sector = "A"
    sector_path = Path("data/all_data") / f"{sector}.csv"
    assert sector_path.exists(), f"Missing sector CSV: {sector_path}"
    raw_df = pd.read_csv(sector_path)

    # Ensure taxcode exists in raw
    assert "taxcode" in raw_df.columns, "Raw data must contain 'taxcode' column"

    indicators = _pick_numeric_indicators(raw_df, max_cols=2)
    assert indicators, "No numeric indicators found to test"

    print("[INPUT] sector=", sector)
    print("[INPUT] indicators=", indicators)

    # 3) Run compute_tiers_sector to build tiers cache and mapping
    result = compute_tiers_sector(sector=sector, indicators=indicators, k=8, algorithm="kmeans")

    # 4) Validate tiers payload contains taxcode in companies
    tiers = result.get("tier_labels", [])
    print("[OUTPUT] tiers length=", len(tiers))
    found_company = False
    for item in tiers:
        for _, payload in item.items():
            companies = payload.get("tiers_companies", [])
            if companies:
                # Print a sample for inspection
                print("[OUTPUT] sample company:", companies[0])
                assert "taxcode" in companies[0], "tiers_companies entries must include 'taxcode'"
                found_company = True
                break
        if found_company:
            break
    assert found_company, "No companies found in tiers to validate 'taxcode' presence"

    # Done: taxcode is present in tiers_companies; that's the required API contract


