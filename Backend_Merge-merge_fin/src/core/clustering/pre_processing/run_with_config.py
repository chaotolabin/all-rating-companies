import json
from pathlib import Path
import argparse
import sys
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from . import run_pipeline
from core import kmeans as core_kmeans


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pipeline with level_value filtering via JSON config")
    parser.add_argument("config", help="Path to JSON config containing pca_dim, k, debug, level_value")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

    pca_dim = int(cfg.get("pca_dim", 128))
    k = int(cfg.get("k", 4))
    debug = bool(cfg.get("debug", False))
    level_value = cfg.get("level_value")
    if isinstance(level_value, (str, bytes)):
        level_value = [str(level_value)]
    if not isinstance(level_value, list):
        level_value = None

    # Step 1+2 (with optional filter)
    E, pca_E, taxcodes = run_pipeline.run_preprocessing(
        lam=float(cfg.get("lam", 11.3)),
        pca_dim=pca_dim,
        W=None,
        data_company=None,
        force_from_files=True,
        level_value=level_value,
        prefer_source=str(cfg.get("prefer_source", "auto")),
    )

    if E.shape[0] == 0:
        print("No data after preprocessing.")
        return

    # Step 3: k-means
    km = core_kmeans.kmeans(E, k=k, n_init=10, max_iter=300, random_state=0)
    labels = km["labels"].tolist()
    inertia = float(km["inertia"]) if "inertia" in km else None
    print(f"n={E.shape[0]}, k={k}, inertia={inertia}")

    # Minimal printout
    for i, t in enumerate(taxcodes.tolist()[:50]):
        print(t, labels[i])


if __name__ == "__main__":
    main()
