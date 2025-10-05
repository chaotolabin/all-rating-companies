import json
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = ROOT / "data/data_cluster"

# Auto-detect base directory for IO: prefer data/ if it exists; otherwise, fallback to ROOT
BASE_DIR = DATA_DIR if DATA_DIR.exists() else ROOT

from . import io

NAMES_JSON_PATH = io.names_json_path()
MATCHING_JSONL_PATH = io.company_matching_jsonl_path()
RATIO_CSV_PATH = io.company_csv_path()


_NAMES_TREE: Optional[Dict[str, Any]] = None
_MATCH_INDEX: Optional[Dict[str, List[List[str]]]] = None
_RATIO_INDEX: Optional[Dict[str, Dict[str, Any]]] = None


def _load_names_tree() -> Dict[str, Any]:
    """Load and cache the names tree from `names.json`.

    Raises FileNotFoundError or JSONDecodeError if the file cannot be read.
    """
    global _NAMES_TREE
    if _NAMES_TREE is None:
        text = NAMES_JSON_PATH.read_text(encoding="utf-8")
        _NAMES_TREE = json.loads(text)
    return _NAMES_TREE


def _load_match_index() -> Dict[str, List[List[str]]]:
    global _MATCH_INDEX
    if _MATCH_INDEX is not None:
        return _MATCH_INDEX

    index: Dict[str, List[List[str]]] = {}
    for item in io.iter_jsonl(MATCHING_JSONL_PATH):
        taxcode = str(item.get("taxcode", "")).strip()
        matches = item.get("matches", [])
        token_paths: List[List[str]] = []
        for m in matches:
            if not isinstance(m, str):
                continue
            tokens = [t for t in m.split("-") if t]
            if tokens:
                token_paths.append(tokens)
        if taxcode and token_paths:
            existing = index.get(taxcode)
            if existing is None:
                index[taxcode] = token_paths
            else:
                for p in token_paths:
                    if p not in existing:
                        existing.append(p)

    _MATCH_INDEX = index
    return _MATCH_INDEX


def get_match_paths(taxcode: str) -> List[List[str]]:
    """Return the list of matched sector token-paths for a taxcode from
    company_matching.jsonl. Each path is a list of tokens, e.g., ['A','1','16','161','1610'].
    Returns an empty list if none.
    """
    taxcode = str(taxcode).strip()
    if not taxcode:
        return []
    return _load_match_index().get(taxcode, [])


def _try_get_embedding_from_tokens(tree: Dict[str, Any], tokens: List[str]) -> Optional[List[float]]:
    node: Any = tree
    last_embedding: Optional[List[float]] = None
    for token in tokens:
        if not isinstance(node, dict):
            break
        nxt = node.get(token)
        if not isinstance(nxt, dict):
            break
        node = nxt
        emb = node.get("embedding")
        if isinstance(emb, list):
            last_embedding = emb  # keep deepest available embedding along the path
    return last_embedding


def get_embedding(taxcode: str) -> Optional[List[float]]:
    """
    Given a taxcode, return the embedding vector from names.json using the
    first available match path from company_matching.jsonl. If multiple
    embeddings exist along the path, prefer the deepest one.
    Returns None if not found.
    """
    taxcode = str(taxcode).strip()
    if not taxcode:
        return None
    names_tree = _load_names_tree()
    match_index = _load_match_index()
    token_paths = match_index.get(taxcode)
    if not token_paths:
        return None
    # Prefer deeper paths first
    token_paths = sorted(token_paths, key=lambda p: len(p), reverse=True)
    for tokens in token_paths:
        emb = _try_get_embedding_from_tokens(names_tree, tokens)
        if emb is not None:
            return emb
    return None


def _safe_float(value: Any) -> Optional[float]:
    """Try to convert value to float, handling common formats.

    Returns None for empty values or unparsable data.
    """
    if value is None:
        return None
    s = str(value).strip()
    if s == "" or s.lower() == "nan":
        return None
    # handle common comma decimal separators e.g. "1,23"
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except Exception:
        return None


def _load_ratio_index() -> Dict[str, Dict[str, Any]]:
    """
    Build an index taxcode -> latest row (by yearreport) as dict.
    """
    global _RATIO_INDEX
    if _RATIO_INDEX is not None:
        return _RATIO_INDEX

    index: Dict[str, Dict[str, Any]] = {}
    if not RATIO_CSV_PATH.exists():
        _RATIO_INDEX = index
        return _RATIO_INDEX

    rows = io.read_csv_rows(RATIO_CSV_PATH)
    for row in rows:
        taxcode = str((row.get("taxcode") or "")).strip()
        if not taxcode:
            continue
        yr = _safe_float(row.get("yearreport"))
        prev = index.get(taxcode)
        prev_yr = _safe_float(prev.get("yearreport")) if prev else None
        if prev is None or (yr is not None and (prev_yr is None or yr > prev_yr)):
            index[taxcode] = row

    _RATIO_INDEX = index
    return _RATIO_INDEX


def get_vector_quy_mo(taxcode: str) -> List[float]:
    """
    Return [STD_RTD13, STD_RTD14, STD_RTD31, empl_qtty] for the latest year.
    If more than 2 values are null (None/empty/non-numeric), return empty list.
    """
    taxcode = str(taxcode).strip()
    if not taxcode:
        return []
    ratio_index = _load_ratio_index()
    row = ratio_index.get(taxcode)
    if not row:
        return []

    keys = ["STD_RTD13", "STD_RTD14", "STD_RTD31", "empl_qtty"]
    values: List[Optional[float]] = [_safe_float(row.get(k)) for k in keys]

    null_count = sum(1 for v in values if v is None)
    if null_count > 2:
        return []

    return [v if v is not None else 0.0 for v in values]


def _get_leading_letter(s: str) -> str:
    """Extract leading letters from a string."""
    s = s.strip()
    if not s:
        return ""
    # if hyphen separated, take first token and then its leading letters
    first_token = s.split("-")[0]
    i = 0
    while i < len(first_token) and first_token[i].isalpha():
        i += 1
    return first_token[:i]


def get_ma_nganh(taxcode: str) -> str:
    """
    Return the top-level industry letter (e.g., 'A', 'B', 'C', ...)
    for the given taxcode. Prefer the letter prefix of the sector code if present;
    otherwise, use the first token from the matched sector path (from company_matching.jsonl).
    Return empty string if not found.
    """
    taxcode = str(taxcode).strip()
    if not taxcode:
        return ""

    # 1) Try to read sector code from CSV latest row and extract the letter
    row = _load_ratio_index().get(taxcode)
    code_str = ""
    if row:
        preferred_fields = (
            "sector_unique_id",
            "sector_id",
            "sector",
            "sectorid",
            "industrycode",
            "industry_code",
            "industry",
            "ma_nganh",
            "nganh",
            "sector_code",
            "sectorcode",
        )
        lower_map = {k.lower(): k for k in row.keys()}
        for cand in preferred_fields:
            real_key = lower_map.get(cand)
            if real_key and row.get(real_key) is not None:
                code_str = str(row.get(real_key)).strip()
                if code_str:
                    break

    letter = _get_leading_letter(code_str)
    if letter:
        return letter

    # 2) Fallback to match index: use the first token from any matched path
    match_index = _load_match_index()
    token_paths = match_index.get(taxcode) or []
    if token_paths:
        # choose a deepest path first, then take its first token
        token_paths = sorted(token_paths, key=lambda p: len(p), reverse=True)
        first_tok = token_paths[0][0] if token_paths[0] else ""
        if first_tok and first_tok.isalpha():
            return first_tok

    return ""


__all__ = [
    "get_embedding",
    "get_vector_quy_mo",
    "get_ma_nganh",
    "get_match_paths",
]
