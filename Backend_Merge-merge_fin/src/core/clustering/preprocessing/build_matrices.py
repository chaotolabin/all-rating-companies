"""Build V (sector embeddings) and Q (scale vectors) matrices for companies.

Behavior:
- Ensure `names.json` and `company_matching.jsonl` exist; if not, run
  `build_names.main()` and/or `company_matching.main()` to create them.
- For each company (taxcode) listed in `company_matching.jsonl`, fetch the
  sector embedding via `get_base_data.get_embedding` and the scale vector via
  `get_base_data.get_vector_quy_mo`.
- Filter out companies where either embedding or scale vector is missing/empty.

Returns:
    (V, Q, taxcodes) where V and Q are lists of equal-length numeric vectors and
    `taxcodes` is the parallel list of taxcodes kept.
"""
from typing import List, Tuple, Optional, Dict, Any, Set
import csv

from . import io
from . import get_base_data


try:
    import numpy as np
except Exception as exc:  # pragma: no cover - environment dependent
    raise RuntimeError("numpy is required for build_matrices; please install it (pip install numpy)") from exc



def build_matrices(tax_iterable: Optional[object] = None) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """Build and return (V, Q, taxcodes).

    V: list of sector embedding vectors (list[float])
    Q: list of scale vectors (list[float])
    taxcodes: list of taxcode strings corresponding to rows in V and Q
    """
    # If a tax_iterable is passed, build matrices from it; otherwise read files
    
    
    if tax_iterable is None:

        # prefer CSV as the default source of taxcodes
        rows = io.read_csv_rows(io.company_csv_path())
        if rows:
           
            # build tax_list from CSV and delegate
            tax_list = tax_list_from_csv(io.company_csv_path())
            V, Q, taxcodes = build_matrices_from_taxlist(tax_list)
            
        else:
            
            # fallback: iterate company_matching.jsonl (legacy behavior)
            V: List[List[float]] = []
            Q: List[List[float]] = []
            taxcodes: List[str] = []
            for item in io.iter_jsonl(io.company_matching_jsonl_path()):
                taxcode = str(item.get("taxcode", "")).strip()
                if not taxcode:
                    continue

                emb = get_base_data.get_embedding(taxcode)
                vec = get_base_data.get_vector_quy_mo(taxcode)
                if emb is None:
                    continue
                # vec may be a list or numpy array; test emptiness safely
                if vec is None:
                    continue
                try:
                    if hasattr(vec, "__len__") and len(vec) == 0:
                        continue
                except Exception:
                    # if len() fails, treat as non-empty
                    pass
                
                V.append(emb)
                Q.append(vec)

                
                taxcodes.append(taxcode)

    else:
        # delegate iterable handling to the helper to avoid duplicate logic
        V, Q, taxcodes = build_matrices_from_taxlist(tax_iterable)
        # best-effort: also export invalid entries intersecting with CSV file
        try:
            # normalize inputs
            provided_list = []
            for it in tax_iterable:
                if isinstance(it, str):
                    provided_list.append(it.strip())
                elif isinstance(it, dict):
                    t = it.get("taxcode")
                    if t:
                        provided_list.append(str(t).strip())
                else:
                    provided_list.append(str(it).strip())
        except Exception:
            pass

    # convert to numpy arrays
    # avoid ambiguous truth checks on numpy arrays
    empty = False
    if isinstance(V, list):
        empty = len(V) == 0
    elif isinstance(V, np.ndarray):
        empty = V.size == 0
    else:
        try:
            empty = len(V) == 0
        except Exception:
            empty = False

    if empty:
        v_arr = np.empty((0, 0), dtype=float)
        q_arr = np.empty((0, 0), dtype=float)
        tc_arr = np.array(taxcodes, dtype=object)
        return v_arr, q_arr, tc_arr

    try:
        v_arr = np.array(V, dtype=float)
    except Exception as exc:
        raise ValueError("Sector embeddings (V) have inconsistent lengths or non-numeric values") from exc

    try:
        q_arr = np.array(Q, dtype=float)
    except Exception as exc:
        raise ValueError("Scale vectors (Q) have inconsistent lengths or non-numeric values") from exc

    tc_arr = np.array(taxcodes, dtype=object)
    return v_arr, q_arr, tc_arr


def build_matrices_from_taxlist(tax_iterable) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """Build V, Q, taxcodes arrays from an iterable of taxcodes or dicts.

    Accepts an iterable of strings or dicts (with 'taxcode' key). Filters out
    entries missing embeddings or scale vectors.
    """
    tax_list = []
    for it in tax_iterable:
        if isinstance(it, str):
            tax_list.append(it.strip())
        elif isinstance(it, dict):
            t = it.get("taxcode") or it.get("taxCode") or it.get("tax_code")
            if t:
                tax_list.append(str(t).strip())
        else:
            tax_list.append(str(it).strip())

    V_list: List[List[float]] = []
    Q_list: List[List[float]] = []
    kept: List[str] = []
    invalid: Set[str] = set()
    for tax in tax_list:
        if not tax:
            continue
        # Invalidate if multiple sector matches
        match_paths = []
        try:
            match_paths = get_base_data.get_match_paths(tax)
        except Exception:
            match_paths = []
        if match_paths and len(match_paths) > 1:
            invalid.add(tax)
            continue

        emb = get_base_data.get_embedding(tax)
        vec = get_base_data.get_vector_quy_mo(tax)
        if emb is None:
            invalid.add(tax)
            continue
        if vec is None:
            invalid.add(tax)
            continue
        try:
            if hasattr(vec, "__len__") and len(vec) == 0:
                invalid.add(tax)
                continue
        except Exception:
            pass
        V_list.append(emb)
        Q_list.append(vec)
        kept.append(tax)

    if not V_list:
        V = np.empty((0, 0), dtype=float)
        Q = np.empty((0, 0), dtype=float)
        taxcodes = np.array(kept, dtype=object)
    else:
        V = np.array(V_list, dtype=float)
        Q = np.array(Q_list, dtype=float)
        taxcodes = np.array(kept, dtype=object)
    return V, Q, taxcodes


def tax_list_from_csv(csv_path, tax_field: Optional[str] = None, sector_field: Optional[str] = None, sector_values: Optional[object] = None) -> List[str]:
    """Read a CSV file and return a list of taxcodes.

    Parameters
    - csv_path: path-like accepted by `io.read_csv_rows`
    - tax_field: optional column name to use for taxcode; if None, tries to find
      a column named 'taxcode' (case-insensitive).
    - sector_field: optional column name to filter on (if provided, only rows
      where that column equals one of `sector_values` are kept).
    - sector_values: a single value or iterable of values to keep when
      `sector_field` is provided.

    Returns list of unique taxcode strings (preserves file order for first
    occurrence).
    """
    rows = io.read_csv_rows(csv_path)
    if not rows:
        return []

    # determine tax field
    fnames = list(rows[0].keys())
    if tax_field is None:
        lower = [f.lower() for f in fnames]
        try:
            tax_field = fnames[lower.index("taxcode")]
        except ValueError:
            # fallback: pick first field that contains 'tax'
            for f, lf in zip(fnames, lower):
                if "tax" in lf:
                    tax_field = f
                    break
    if tax_field is None:
        raise RuntimeError("Could not determine taxcode column in CSV; pass tax_field explicitly")

    # normalize sector_values to set for quick membership tests
    if sector_field is not None and sector_values is not None:
        if not hasattr(sector_values, "__iter__") or isinstance(sector_values, (str, bytes)):
            sector_values_set = {sector_values}
        else:
            sector_values_set = set(sector_values)
    else:
        sector_values_set = None

    seen = set()
    out = []
    for r in rows:
        tax = (r.get(tax_field) or "").strip()
        if not tax:
            continue
        if sector_field and sector_values_set is not None:
            val = (r.get(sector_field) or "")
            if val not in sector_values_set:
                continue
        if tax not in seen:
            seen.add(tax)
            out.append(tax)
    return out


if __name__ == "__main__":
    V, Q, taxcodes = build_matrices()
    print(f"Built matrices: V={V.shape}, Q={Q.shape}, kept={len(taxcodes)}")
