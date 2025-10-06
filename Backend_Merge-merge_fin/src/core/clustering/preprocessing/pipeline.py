"""Orchestrator for the preprocessing pipeline (filter -> Step 1 + Step 2).

Provides a single entrypoint `run_preprocessing` that can optionally filter the
company set by industry tree (via `level_value`), builds embedding and scale
matrices (V/Q) or accepts provided data, then processes them to produce the
final embeddings matrix and its 2-D PCA projection.
"""
from typing import Optional, Tuple, List

import numpy as np

from . import build_matrices
from . import process_matrices
from .sector_filter import filter_companies_by_sectors
from . import io as pp_io
import os
import pandas as pd

def _get_taxcodes_for_year(year: Optional[int]) -> Optional[List[str]]:
    """Extract taxcodes for a specific year from CSV data. If year is None, return all taxcodes.
    If a filtered file exists in #data/prepare, load from it; else, filter and save for future use.
    """
    prepare_dir = os.path.join(os.path.dirname(pp_io.company_csv_path()), "..", "..", "data", "prepare")
    os.makedirs(prepare_dir, exist_ok=True)
    if year is not None:
        filtered_path = os.path.join(prepare_dir, f"year_{year}.csv")
        if os.path.isfile(filtered_path):
            # Read taxcodes from cached file
            try:
                with open(filtered_path, "r", encoding="utf-8") as f:
                    return [line.strip() for line in f if line.strip()]
            except Exception:
                pass  # fallback to normal logic if file read fails

    rows = pp_io.read_csv_rows(pp_io.company_csv_path())
    if not rows:
        return None
    fnames = list(rows[0].keys())
    lower = [f.lower() for f in fnames]
    # tax field
    tax_field: Optional[str] = None
    try:
        tax_field = fnames[lower.index("taxcode")]
    except ValueError:
        for f, lf in zip(fnames, lower):
            if "tax" in lf:
                tax_field = f
                break

    if not tax_field:
        return None

    # If year is None, return all taxcodes without year filtering
    if year is None:
        seen = set()
        out: List[str] = []
        for r in rows:
            try:
                t = str((r.get(tax_field) or "")).strip()
            except Exception:
                continue
            if not t or t in seen:
                continue
            seen.add(t)
            out.append(t)
        return out

    # Year filtering logic (original behavior)
    year_field: Optional[str] = None
    try:
        year_field = fnames[lower.index("yearreport")]
    except ValueError:
        for f, lf in zip(fnames, lower):
            if "year" in lf:
                year_field = f
                break
    if not year_field:
        return None
    # Normalize requested year to integer-like string (e.g., '2024.0' -> '2024')
    try:
        requested_year_str = str(int(year)).strip()
    except Exception:
        requested_year_str = str(year).strip()

    seen_taxcodes = set()
    filtered_taxcodes: List[str] = []
    for row in rows:
        try:
            csv_year_raw = str((row.get(year_field) or "")).strip()
            try:
                csv_year_str = str(int(float(csv_year_raw)))
            except Exception:
                csv_year_str = csv_year_raw
            if csv_year_str != requested_year_str:
                continue
            taxcode_value = str((row.get(tax_field) or "")).strip()
        except Exception:
            continue
        if not taxcode_value or taxcode_value in seen_taxcodes:
            continue
        seen_taxcodes.add(taxcode_value)
        filtered_taxcodes.append(taxcode_value)

    # Save filtered taxcodes for future use
    if year is not None:
        try:
            with open(filtered_path, "w", encoding="utf-8") as f:
                for t in filtered_taxcodes:
                    f.write(f"{t}\n")
        except Exception:
            pass  # ignore save errors

    return filtered_taxcodes


def run_preprocessing(
    lam: float = 11.3,
    pca_dim: int = 128,
    W: Optional[np.ndarray] = None,
    data_company: Optional[object] = None,
    *,
    force_from_files: bool = False,
    level_value: Optional[List[str]] = None,
    year: Optional[int] = 2024,
    cache_dir: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Step 1 and Step 2 and return (embeddings, pca_2d, taxcodes, q_norms).

    Parameters
    - lam: multiplier for embedding matrix V (default 11.3)
    - pca_dim: PCA dimension for V (default 128)
    - W: optional column weights for Q (default None -> internal default)
    - data_company: if None, read defaults from files; otherwise may be:
        * tuple/list (V, Q, taxcodes)
        * iterable of taxcode strings or dicts with 'taxcode'
        - force_from_files: if True, ignore `data_company` and read/build from
            repository files (names.json / company_matching / CSV) before building matrices.
        - year: only keep companies where CSV field 'yearreport' equals this value (default 2024).

    Returns
    - embeddings: np.ndarray (n x d)
    - pca_2d: np.ndarray (n x 2)
    - taxcodes: np.ndarray (n,) dtype object
    - q_norms: np.ndarray (n,) dtype float, L2 norm of the min-max scaled Q row
    """

    # Step 0: Year filter first from CSV
    year_taxcodes = _get_taxcodes_for_year(year)


    # Step 1: optionally filter by sector, then intersect with year list
    filtered_taxcodes: Optional[List[str]] = None
    if level_value:
        try:
            sector_rows = filter_companies_by_sectors(level_value)
            seen = set()
            sector_taxcodes: List[str] = []
            for r in sector_rows:
                t = str(r.get("taxcode", "")).strip()
                if t and t not in seen:
                    seen.add(t)
                    sector_taxcodes.append(t)
            if year_taxcodes is not None:
                yset = set(year_taxcodes)
                filtered_taxcodes = [t for t in sector_taxcodes if t in yset]
            else:
                filtered_taxcodes = sector_taxcodes
        except Exception:
            filtered_taxcodes = []
    else:
        # No sector filter: use year restriction if available
        if year_taxcodes is not None:
            filtered_taxcodes = list(year_taxcodes)

    # Debug/log
    try:
        _cnt = 0 if filtered_taxcodes is None else len(filtered_taxcodes)
    except Exception:
        _cnt = 0
    print("year", year, "selected_taxcodes", _cnt)

    # Step 2: obtain V (embedding_matrix), Q (scale_matrix), taxcodes
    if filtered_taxcodes is not None:
        embedding_matrix, scale_matrix, taxcodes = build_matrices.build_matrices(filtered_taxcodes)

    elif data_company is not None:
        # for iterable input: intersect with year restriction if available
        try:
            provided: List[str] = []
            for it in data_company:  # type: ignore
                if isinstance(it, str):
                    provided.append(it.strip())
                elif isinstance(it, dict):
                    t = it.get("taxcode") or it.get("taxCode") or it.get("tax_code")
                    if t:
                        provided.append(str(t).strip())
                else:
                    provided.append(str(it).strip())
            if year_taxcodes is not None:
                yset = set(year_taxcodes)
                provided = [t for t in provided if t in yset]
            embedding_matrix, scale_matrix, taxcodes = build_matrices.build_matrices(provided)
        except Exception:
            embedding_matrix, scale_matrix, taxcodes = build_matrices.build_matrices()
        
        
    else:
        if year_taxcodes is not None:
            embedding_matrix, scale_matrix, taxcodes = build_matrices.build_matrices(year_taxcodes)
        else:
            embedding_matrix, scale_matrix, taxcodes = build_matrices.build_matrices()

    # Basic validation
    if not isinstance(embedding_matrix, np.ndarray) or not isinstance(scale_matrix, np.ndarray):
        raise TypeError("build_matrices must return numpy arrays for V and Q")
    if embedding_matrix.ndim != 2 or scale_matrix.ndim != 2:
        raise ValueError("V and Q must be 2-D arrays")
    if embedding_matrix.shape[0] != scale_matrix.shape[0]:
        raise ValueError("V and Q must have same number of rows")


    # Step 3: process matrices
    # Build cache_tag from year and level_value (group). Example: years_filter_list_A_128
    cache_tag = None
    try:
        parts = ["years_filter_list"]
        if year is not None:
            parts.append(str(year))
        if level_value:
            # use first group/item if list-like; join multiple with _
            if isinstance(level_value, list):
                group = "_".join([str(x) for x in level_value])
            else:
                group = str(level_value)
            # sanitize group to alnum + underscore
            import re

            group_san = re.sub(r"[^0-9A-Za-z]+", "_", group)
            parts.append(group_san)
        parts.append(str(int(pca_dim)))
        cache_tag = "_".join(parts)
    except Exception:
        cache_tag = None

    embeddings, pca_2d = process_matrices.process_matrices(
        embedding_matrix, scale_matrix, lam=lam, W=W, pca_dim=pca_dim, cache_tag=cache_tag, cache_dir=cache_dir
    )
    # Compute size per company from normalized Q (same scaling used inside processing)
    try:
        Q_scaled_for_size = process_matrices._minmax_scale_minus1_1(scale_matrix)
        q_norms = np.linalg.norm(Q_scaled_for_size.astype(float), axis=1)
    except Exception:
        q_norms = np.zeros((scale_matrix.shape[0],), dtype=float)

    return embeddings, pca_2d, taxcodes, q_norms


__all__ = ["run_preprocessing"]


def main():
    E, pca_2d, taxcodes, sizes = run_preprocessing(
                lam=11.3,
                pca_dim=128,
                W=None,
                data_company=None,
                force_from_files=False,
                level_value=None,
                year=2024,
            )
    
if __name__ == "__main__":
    main()