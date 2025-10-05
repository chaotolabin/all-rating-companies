import os
from pathlib import Path
import tempfile
import json

import numpy as np
import pandas as pd

from src.core.tiering.services.tiers import compute_tiers_all, compute_tiers_sector
from src.core.tiering.services.scorer import score_companies


def _clear_repo_cache():
    # Find repo root by locating pyproject.toml
    here = Path(__file__).resolve()
    root = None
    for p in [here.parent, here.parent.parent, here.parent.parent.parent, here.parent.parent.parent.parent]:
        if (p / "pyproject.toml").exists():
            root = p
            break
    if root is None:
        return
    for sub in [root / "cache" / "preprocessed", root / "cache" / "tiers"]:
        if sub.exists():
            for item in sub.glob("*"):
                try:
                    if item.is_dir():
                        import shutil
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)
                except Exception:
                    pass

def test_score_companies_all_sector_print_io():
    print("\n=== TEST: score_companies (all sectors) ===")
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            _clear_repo_cache()
            data_dir = Path("data/all_data")
            data_dir.mkdir(parents=True, exist_ok=True)

            # Create mock sector A data (20 rows)
            df = pd.DataFrame({
                'taxcode': [f'COMP{i:03d}' for i in range(1, 21)],
                'sector_unique_id': [f'A{i:03d}' for i in range(1, 21)],
                'yearreport': [2023] * 20,
                'X1': [i * 0.5 for i in range(1, 21)],
                'X2': [i * 2.0 for i in range(1, 21)],
                'X1_normalized': [i * 0.05 for i in range(1, 21)],
                'X2_normalized': [i * 0.05 for i in range(1, 21)],
            })
            (data_dir / "A.csv").write_text(df.to_csv(index=False))

            indicators = ["X1", "X2"]
            weights = [0.7, 0.3]
            print(f"INPUT - indicators: {indicators}, weights: {weights}")

            # Ensure tiers exist (compute will also save cache/tiers)
            res_all = compute_tiers_all(indicators=indicators, weights=weights, k=8, algorithm="kmeans")
            print(f"TIERS ALL - tier_labels: {res_all.get('tier_labels')}")
            print(f"TIERS ALL - boundaries: {res_all.get('boundaries')}")

            # Build companies payload using values from rows 1..3
            companies = []
            for row_idx in [0, 5, 10]:
                row = df.iloc[row_idx]
                companies.append({
                    "taxcode": row["taxcode"],
                    "sector": None,
                    "cluster_label": None,
                    "indicators": indicators,
                    "weights": weights,
                    # Provide indicator values in the company object as flat keys per spec
                    "X1": float(row["X1"]),
                    "X2": float(row["X2"]),
                })

            print("INPUT - companies:")
            print(json.dumps(companies, indent=2))

            scored = score_companies(companies)
            print("OUTPUT - scored:")
            print(json.dumps(scored, indent=2))

            assert isinstance(scored, list)
            assert len(scored) > 0

        finally:
            os.chdir(cwd)


def test_score_companies_sector_print_io():
    print("\n=== TEST: score_companies (specific sector) ===")
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            _clear_repo_cache()
            data_dir = Path("data/all_data")
            data_dir.mkdir(parents=True, exist_ok=True)

            # Create mock sector A data (20 rows)
            df = pd.DataFrame({
                'taxcode': [f'COMP{i:03d}' for i in range(1, 21)],
                'sector_unique_id': [f'A{i:03d}' for i in range(1, 21)],
                'yearreport': [2023] * 20,
                'Y1': [i * 1.0 for i in range(1, 21)],
                'Y1_normalized': [i * 0.05 for i in range(1, 21)],
            })
            (data_dir / "A.csv").write_text(df.to_csv(index=False))

            indicators = ["Y1"]
            print(f"INPUT - sector: A, indicators: {indicators}")

            # Ensure tiers exist for sector A
            res_sector = compute_tiers_sector(sector="A", indicators=indicators, k=8, algorithm="kmeans")
            print(f"TIERS SECTOR - tier_labels: {res_sector.get('tier_labels')}")
            print(f"TIERS SECTOR - boundaries: {res_sector.get('boundaries')}")

            companies = []
            for row_idx in [2, 8, 15]:
                row = df.iloc[row_idx]
                companies.append({
                    "taxcode": row["taxcode"],
                    "sector": "A",
                    "cluster_label": None,
                    "indicators": indicators,
                    # No weights provided -> defaults to 1.0 per indicator
                    "Y1": float(row["Y1"]),
                })

            print("INPUT - companies:")
            print(json.dumps(companies, indent=2))

            scored = score_companies(companies)
            print("OUTPUT - scored:")
            print(json.dumps(scored, indent=2))

            assert isinstance(scored, list)
            assert len(scored) > 0

        finally:
            os.chdir(cwd)


