"""Orchestrator for the preprocessing pipeline (filter -> Step 1 + Step 2).

Provides a single entrypoint `run_preprocessing` that can optionally filter the
company set by industry tree (via `level_value`), builds V/Q (or accepts provided
data), then processes them to produce E and 2-D PCA.
"""
from typing import Optional, Tuple, List

import numpy as np

from . import build_matrices
from . import process_matrices
from .sector_filter import filter_companies_by_sectors
from . import io as pp_io


def _get_taxcodes_for_year(y: int) -> Optional[List[str]]:
    """Extract taxcodes for a specific year from CSV data."""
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
    # year field
    year_field: Optional[str] = None
    try:
        year_field = fnames[lower.index("yearreport")]
    except ValueError:
        for f, lf in zip(fnames, lower):
            if "year" in lf:
                year_field = f
                break
    if not tax_field or not year_field:
        return None
    ystr = str(y).strip()
    seen = set()
    out: List[str] = []
    for r in rows:
        try:
            if str((r.get(year_field) or "")).strip() != ystr:
                continue
            t = str((r.get(tax_field) or "")).strip()
        except Exception:
            continue
        if not t or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def run_preprocessing(
    lam: float = 11.3,
    pca_dim: int = 128,
    W: Optional[np.ndarray] = None,
    data_company: Optional[object] = None,
    *,
    force_from_files: bool = False,
    level_value: Optional[List[str]] = None,
    year: int = 2024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Step 1 and Step 2 and return (E, pca_E, taxcodes).

    Parameters
    - lam: multiplier for V (default 11.3)
    - pca_dim: PCA dimension for V (default 128)
    - W: weights for Q columns (default None -> internal default)
    - data_company: if None, read defaults from files; otherwise may be:
        * tuple/list (V, Q, taxcodes)
        * iterable of taxcode strings or dicts with 'taxcode'
        - force_from_files: if True, ignore `data_company` and read/build from
            repository files (names.json / company_matching / CSV) before building matrices.
        - year: only keep companies where CSV field 'yearreport' equals this value (default 2024).

    Returns
    - E: np.ndarray (n x d)
    - pca_E: np.ndarray (n x 2)
    - taxcodes: np.ndarray (n,) dtype object
    - sizes: np.ndarray (n,) dtype float, độ dài (L2) của vector Q sau chuẩn hóa [-1,1] theo hàng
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

    # Step 2: obtain V, Q, taxcodes
    if filtered_taxcodes is not None:
        V, Q, taxcodes = build_matrices.build_matrices(filtered_taxcodes)
    elif isinstance(data_company, (list, tuple)) and len(data_company) == 3:
        V = np.asarray(data_company[0], dtype=float)
        Q = np.asarray(data_company[1], dtype=float)
        taxcodes = np.asarray(data_company[2], dtype=object)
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
            V, Q, taxcodes = build_matrices.build_matrices(provided)
        except Exception:
            V, Q, taxcodes = build_matrices.build_matrices()
    else:
        if year_taxcodes is not None:
            V, Q, taxcodes = build_matrices.build_matrices(year_taxcodes)
        else:
            V, Q, taxcodes = build_matrices.build_matrices()
    # Basic validation
    if not isinstance(V, np.ndarray) or not isinstance(Q, np.ndarray):
        raise TypeError("build_matrices must return numpy arrays for V and Q")
    if V.ndim != 2 or Q.ndim != 2:
        raise ValueError("V and Q must be 2-D arrays")
    if V.shape[0] != Q.shape[0]:
        raise ValueError("V and Q must have same number of rows")

    # Step 2: process matrices
    E, pca_E = process_matrices.process_matrices(V, Q, lam=lam, W=W, pca_dim=pca_dim)
    # Save E with taxcodes to file
    taxcodes_column = taxcodes.reshape(-1, 1)
    data_with_taxcode = np.concatenate([taxcodes_column, E], axis=1)
    np.savetxt("E.txt", data_with_taxcode, delimiter=",", 
              fmt=['%s'] + ['%.15f'] * E.shape[1])
    # Compute size per company from normalized Q (same scaling used inside processing)
    try:
        Q_scaled_for_size = process_matrices._minmax_scale_minus1_1(Q)
        sizes = np.linalg.norm(Q_scaled_for_size.astype(float), axis=1)
    except Exception:
        sizes = np.zeros((Q.shape[0],), dtype=float)

    return E, pca_E, taxcodes, sizes


__all__ = ["run_preprocessing"]
