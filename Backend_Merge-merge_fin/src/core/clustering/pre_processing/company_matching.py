import csv
import json
from pathlib import Path
from typing import Dict, List

try:
    import numpy as np  # type: ignore
except Exception:
    np = None  # type: ignore

from src.core.clustering.data_structure.sector_trie import (
    build_trie_from_file,
    find_by_sector_id,
    build_adjacency_from_file,
    adj_node_exists,
    adj_exists_exact,
    tokenize_letter_prefixed_compact,
)


from . import io

NAMES_JSON = io.names_json_path()
COMPANY_CSV = io.company_csv_path()
OUTPUT_JSONL = io.company_matching_jsonl_path()


def choose_sector_column(header: List[str]) -> str | None:
    lower = [h.lower() for h in header]
    for cand in ("sector_id", "sector_unique_id", "sector", "sectorid"):
        if cand in lower:
            return header[lower.index(cand)]
    return None


def match_with_letter_prefix_adj(adj: Dict, sector_id: str) -> List[List[str]]:
    # Split into prefix letters and digits
    s = sector_id.strip()
    if not s or not s[0].isalpha():
        return []
    i = 0
    while i < len(s) and s[i].isalpha():
        i += 1
    prefix = s[:i]
    digits = s[i:]
    if digits and not digits.isdigit():
        return []

    matches: List[List[str]] = []
    if not digits:
        # Only prefix letter (e.g., "A")
        if adj_exists_exact(adj, [prefix]):
            matches.append([prefix])
        return matches

    # Try two starting granularities after the prefix: 1 digit, then 2 digits (if available)
    for start_len in (1, 2):
        if len(digits) < start_len:
            continue
        tokens_path: List[str] = [prefix, digits[:start_len]]
        if not adj_node_exists(adj, tokens_path):
            continue
        # If start_len already equals total digits, we've reached full immediately
        full_reached = (start_len == len(digits))
        for L in range(start_len + 1, len(digits) + 1):
            sub = digits[:L]
            next_tokens = tokens_path + [sub]
            if not adj_node_exists(adj, next_tokens):
                break
            tokens_path = next_tokens
            if L == len(digits):
                full_reached = True
        if full_reached and adj_exists_exact(adj, tokens_path):
            matches.append(tokens_path)

    return matches


def match_numeric_with_adjacency(adj: Dict, sector_id: str) -> List[List[str]]:
    if not sector_id or not sector_id.isdigit():
        return []
    results: List[List[str]] = []
    roots = sorted(adj.get("children", {}).get("", []))
    first = sector_id[0]
    first2 = sector_id[:2] if len(sector_id) >= 2 else None
    for root_tok in roots:
        # Try only starts of length 1 and (if available) 2
        for start in ([first] + ([first2] if first2 else [])):
            if start is None:
                continue
            # Start path with initial token
            tokens_path: List[str] = [root_tok, start]
            if not adj_node_exists(adj, tokens_path):
                continue
            # Extend progressively by APPENDING next prefixes: 3,4,... up to full length
            full_reached = (start == sector_id)
            for L in range(len(start) + 1, len(sector_id) + 1):
                prefix = sector_id[:L]
                next_tokens = tokens_path + [prefix]
                if not adj_node_exists(adj, next_tokens):
                    break
                tokens_path = next_tokens
                if L == len(sector_id):
                    full_reached = True
            # Only accept if full sector_id was reached in the path
            if full_reached and adj_node_exists(adj, tokens_path):
                results.append(tokens_path)
    return results


def main() -> None:
    trie = build_trie_from_file(NAMES_JSON)
    adj = build_adjacency_from_file(NAMES_JSON)

    rows = io.read_csv_rows(COMPANY_CSV)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    tax_field = next((c for c in fieldnames if c.lower() == "taxcode"), None)
    if not tax_field:
        raise RuntimeError("CSV missing required 'taxcode' column")
    sector_field = choose_sector_column(fieldnames)
    if not sector_field:
        raise RuntimeError("CSV missing sector id column (sector_id/sector_unique_id)")

    taxcodes_list: List[str] = []
    sectors_list: List[str] = []
    for row in rows:
        taxcodes_list.append((row.get(tax_field) or "").strip())
        sectors_list.append((row.get(sector_field) or "").strip())

    if np is not None:
        taxcodes = np.array(taxcodes_list, dtype=object)
        sector_ids = np.array(sectors_list, dtype=object)
    else:
        taxcodes = taxcodes_list
        sector_ids = sectors_list

    results: List[Dict] = []
    for idx in range(len(sectors_list)):
        taxcode = taxcodes[idx]
        sector_id = sector_ids[idx]
        if not taxcode or not sector_id:
            continue
        has_prefix = any(ch.isalpha() for ch in str(sector_id).split("-")[0])
        if has_prefix:
            paths = match_with_letter_prefix_adj(adj, str(sector_id))
        else:
            paths = match_numeric_with_adjacency(adj, str(sector_id))
        results.append({
            "taxcode": taxcode,
            "sector_id": sector_id,
            "matches": ["-".join(p) for p in paths],
        })

    io.write_jsonl(OUTPUT_JSONL, results)


if __name__ == "__main__":
    main()
