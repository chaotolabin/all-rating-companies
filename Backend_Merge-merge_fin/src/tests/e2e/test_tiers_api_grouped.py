import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.api.routes import create_app


EXCLUDE_COLS = {"taxcode", "cluster_label", "sector_unique_id", "yearreport", "length_report", "score"}


def pick_numeric_indicators(csv_path: Path, max_cols: int = 2) -> List[str]:
    df = pd.read_csv(csv_path)
    numeric_cols = []
    for col in df.columns:
        if col in EXCLUDE_COLS:
            continue
        try:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().sum() >= 5:  # at least a few numeric values
                numeric_cols.append(col)
        except Exception:
            continue
        if len(numeric_cols) >= max_cols:
            break
    if not numeric_cols:
        raise AssertionError(f"No numeric indicators found in {csv_path}")
    return numeric_cols


def test_tiers_api_grouped_all_and_sector_print_io():
    app = create_app()
    client = app.test_client()

    # Choose a sector file with data
    data_dir = Path("data/all_data")
    # Prefer B.csv as per recent usage, else fallback to any available
    sector_file = data_dir / "B.csv"
    if not sector_file.exists():
        files = sorted(list(data_dir.glob("*.csv")))
        assert files, "No CSV files found in data/all_data"
        sector_file = files[0]

    indicators = pick_numeric_indicators(sector_file, max_cols=2)
    weights = [1.0 for _ in indicators]

    # 1) /tiers/all
    body_all = {
        "indicators": indicators,
        "weights": weights,
        "k": 8,
        "algorithm": "kmeans",
    }
    print("/tiers/all request:", json.dumps(body_all, ensure_ascii=False))
    resp_all = client.post("/tiers/all", json=body_all)
    print("/tiers/all status:", resp_all.status_code)
    print("/tiers/all response:", resp_all.get_data(as_text=True))
    assert resp_all.status_code == 200
    data_all = resp_all.get_json()
    assert isinstance(data_all.get("tier_labels"), list)
    # Optional: ensure each item has structure {"Tn": {"count": int, "tiers_companies": [...]}}
    for item in data_all.get("tier_labels", []):
        assert isinstance(item, dict)
        k = list(item.keys())[0]
        assert k.startswith("T")
        v = item[k]
        assert "count" in v and "tiers_companies" in v

    # 2) /tiers/cluster for a concrete sector
    sector_code = sector_file.stem  # filename without extension (e.g., "B")
    body_sector = {
        "sector": sector_code,
        "indicators": indicators,
        "weights": weights,
        "k": 8,
        "algorithm": "kmeans",
    }
    print("/tiers/cluster request:", json.dumps(body_sector, ensure_ascii=False))
    resp_sector = client.post("/tiers/cluster", json=body_sector)
    print("/tiers/cluster status:", resp_sector.status_code)
    print("/tiers/cluster response:", resp_sector.get_data(as_text=True))
    assert resp_sector.status_code == 200
    data_sector = resp_sector.get_json()
    assert isinstance(data_sector.get("tier_labels"), list)
    for item in data_sector.get("tier_labels", []):
        assert isinstance(item, dict)
        k = list(item.keys())[0]
        assert k.startswith("T")
        v = item[k]
        assert "count" in v and "tiers_companies" in v


