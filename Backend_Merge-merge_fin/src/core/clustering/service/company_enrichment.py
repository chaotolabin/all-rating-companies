"""
Company data enrichment service - Handles industry data enrichment and CSV export.
Single responsibility: Company data transformation only.
"""

from typing import Any, Dict, List, Optional, Tuple

from src.core.clustering.preprocessing import io as pp_io
from src.core.clustering.preprocessing.get_base_data import get_ma_nganh
from src.core.clustering.preprocessing.sector_trie import load_names_tree

# Global cache variables
_NAMES_TREE: Optional[Dict] = None
_COMPANY_MATCHING: Optional[Dict[str, List[str]]] = None

def _get_names_tree() -> Dict:
    """Get names tree with caching."""
    global _NAMES_TREE
    if _NAMES_TREE is None:
        _NAMES_TREE = load_names_tree(pp_io.names_json_path())
    return _NAMES_TREE


def _get_company_matching() -> Dict[str, List[str]]:
    """Get company matching data with caching."""
    global _COMPANY_MATCHING
    if _COMPANY_MATCHING is None:
        _COMPANY_MATCHING = {}
        for item in pp_io.iter_jsonl(pp_io.company_matching_jsonl_path()) or []:
            tax = str(item.get("taxcode", "")).strip()
            paths = [str(m).strip() for m in (item.get("matches") or []) if str(m).strip()]
            if tax and paths:
                _COMPANY_MATCHING[tax] = paths
    return _COMPANY_MATCHING


def _parse_csv_fields(rows: List[Dict], industry_field_req: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Parse tax and industry fields from CSV headers."""
    fnames = list(rows[0].keys())
    lower = [f.lower() for f in fnames]

    # Find tax field
    tax_field: Optional[str] = None
    try:
        tax_field = fnames[lower.index("taxcode")]
    except ValueError:
        for f, lf in zip(fnames, lower):
            if "tax" in lf:
                tax_field = f
                break

    # Find industry field
    ind_field: Optional[str] = None
    if industry_field_req:
        try:
            idx = lower.index(str(industry_field_req).lower())
            ind_field = fnames[idx]
        except ValueError:
            pass

    if not ind_field:
        for cand in ("industrycode", "industry_code", "industry", "ma_nganh", "nganh", "sector_code", "sectorcode", "sector"):
            if cand in lower:
                ind_field = fnames[lower.index(cand)]
                break

    return tax_field, ind_field


def _enrich_industry_data(comp: Dict[str, Any], taxcode: str, match_map: Dict[str, List[str]], names_tree: Dict):
    """Enrich company data with industry information."""
    sector_keys = match_map.get(taxcode) or []
    best_sector_key = None
    if sector_keys:
        best_sector_key = max(sector_keys, key=lambda s: s.count("-") + 1)

    ind_code = "Unknown"
    ind_name = ""
    if best_sector_key:
        toks = [t for t in best_sector_key.split("-") if t]
        node = names_tree
        for tok in toks:
            nxt = node.get(tok)
            if not isinstance(nxt, dict):
                break
            node = nxt
        if isinstance(node, dict):
            ind_name = str(node.get("name", "")) or ind_name

    try:
        ind_code = get_ma_nganh(taxcode) or ind_code
    except Exception:
        pass

    comp["industryCode"] = ind_code if ind_code else "Unknown"
    comp["industryName"] = ind_name or "Unknown"
    comp["industryPath"] = (best_sector_key or comp["industryCode"] or "Unknown")


def _build_companies_map(
    rows: List[Dict],
    tax_field: str,
    taxcodes,
    sizes,
    best_labels,
    pca_2d,
    match_map: Dict[str, List[str]],
    names_tree: Dict,
    n_samples: int,
) -> Tuple[Dict[str, Any], List[str]]:
    """Build companies map with industry enrichment."""
    companies_map: Dict[str, Any] = {}
    industry_by_index: List[str] = ["Unknown"] * n_samples

    index_rows = {(r.get(tax_field) or "").strip(): r for r in rows}
    tax_list = taxcodes.tolist()
    sizes_list = sizes.tolist() if hasattr(sizes, "tolist") else [float(s) for s in sizes]

    for i, t in enumerate(tax_list):
        key = str(t)
        r = index_rows.get(key)
        if r is None:
            continue

        comp = dict(r)
        comp["label"] = int(best_labels[i])
        comp["pca_V"] = [float(pca_2d[i, 0]), float(pca_2d[i, 1])] if pca_2d.shape[1] >= 2 else []
        try:
            comp["size"] = float(sizes_list[i])
        except Exception:
            comp["size"] = 0.0

        _enrich_industry_data(comp, key, match_map, names_tree)
        industry_by_index[i] = comp["industryCode"] or "Unknown"
        companies_map[key] = comp

    return companies_map, industry_by_index


def _export_labels_csv(rows: List[Dict], tax_field: str, taxcodes, best_labels, best_k: int) -> Optional[str]:
    """Export clustering results to CSV file."""
    try:
        fnames = list(rows[0].keys())
        out_fields = list(fnames)
        if "label" not in out_fields:
            out_fields.append("label")

        index_rows = {(r.get(tax_field) or "").strip(): r for r in rows}
        tax_list = taxcodes.tolist()

        out_rows: List[Dict[str, Any]] = []
        for i, t in enumerate(tax_list):
            key = str(t)
            r = index_rows.get(key)
            if r is None:
                continue
            row = dict(r)
            row["label"] = int(best_labels[i])
            out_rows.append(row)

        # TODO: implement actual CSV writing (e.g. pp_io.write_csv)
        return None
    except Exception:
        return None


def enrich_companies_data(
    taxcodes,
    sizes,
    best_labels,
    pca_2d,
    n_samples: int,
    best_k: int,
    industry_field_req: Optional[str],
) -> Tuple[Dict[str, Any], List[str], Optional[str], Optional[str]]:
    """
    Enrich company data with industry information and export CSV.

    Returns:
        Tuple of (companies_map, industry_by_index, chosen_ind_field, labels_csv_path)
    """
    companies_map: Dict[str, Any] = {}
    industry_by_index: List[str] = ["Unknown"] * n_samples
    chosen_ind_field: Optional[str] = None
    labels_csv_path: Optional[str] = None

    rows = pp_io.read_csv_rows(pp_io.company_csv_path())
    if not rows:
        return companies_map, industry_by_index, chosen_ind_field, labels_csv_path

    names_tree = _get_names_tree()
    match_map = _get_company_matching()

    tax_field, ind_field = _parse_csv_fields(rows, industry_field_req)
    chosen_ind_field = ind_field

    if tax_field is None:
        return companies_map, industry_by_index, chosen_ind_field, labels_csv_path

    companies_map, industry_by_index = _build_companies_map(
        rows, tax_field, taxcodes, sizes, best_labels, pca_2d, match_map, names_tree, n_samples
    )

    labels_csv_path = _export_labels_csv(rows, tax_field, taxcodes, best_labels, best_k)

    return companies_map, industry_by_index, chosen_ind_field, labels_csv_path

