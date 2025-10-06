"""I/O helpers for the pre_processing package.

Provide centralized path discovery and small reader/writer utilities so other
modules don't reimplement file path logic or CSV/JSONL sniffing.
"""
from pathlib import Path
import json
import csv
from typing import Iterable, Iterator, Dict, Any, List


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_CLUSTER_DIR = PROJECT_ROOT / "data/data_cluster"

# prefer data/ if it exists
DATA_BASE_DIR = DATA_CLUSTER_DIR if DATA_CLUSTER_DIR.exists() else PROJECT_ROOT


def base_dir() -> Path:
    return DATA_BASE_DIR


def input_name_txt() -> Path:
    return DATA_BASE_DIR / "name.txt"


def input_embedding_txt() -> Path:
    return DATA_BASE_DIR / "embedding.txt"


def names_json_path() -> Path:
    return DATA_BASE_DIR / "names.json"


def company_csv_path() -> Path:
    return DATA_BASE_DIR / "ratio_cleaned_2024.csv"


def company_matching_jsonl_path() -> Path:
    return DATA_BASE_DIR / "company_matching.jsonl"


def write_json(path: Path, obj: Any, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, **kwargs), encoding="utf-8")


def write_jsonl(path: Path, items: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def read_text_lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8").splitlines()


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except Exception:
                continue


def read_csv_rows(path: Path, sniff_delimiters=("\t", ",", ";", "|")) -> List[Dict[str, Any]]:
    """Return all rows from a CSV/TSV file as a list of dicts; try to sniff delimiter."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        sample = f.read(8192)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=list(sniff_delimiters))
            reader = csv.DictReader(f, dialect=dialect)
        except Exception:
            f.seek(0)
            reader = csv.DictReader(f, delimiter="\t")
        return list(reader)
