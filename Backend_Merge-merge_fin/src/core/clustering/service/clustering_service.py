"""
Clustering service - Refactored with functional style.
Pure functions, explicit dependencies, no classes.
"""
from typing import Any, Dict, List, Tuple
import numpy as np

from src.core.clustering.cluster_core.cluster_kmeans import kmeans
from src.core.clustering.cluster_core.metrics import compute_cluster_metrics
from src.core.clustering.preprocessing.pipeline import run_preprocessing
from src.core.clustering.service.clustering_request_validator import validate_and_parse
from src.core.clustering.service.company_enrichment import enrich_companies_data
import csv
from datetime import datetime
from pathlib import Path

def run_clustering(request_params: Dict[str, Any]) -> Dict[str, Any]:
    """Execute complete clustering pipeline (functional style)."""
    # Step 1: Validate
    params = validate_and_parse(request_params)

    # Step 2: Preprocessing
    embedding_data = _run_preprocessing(params)

    # Step 3: Evaluate clustering
    clustering_results = _evaluate_clustering(embedding_data, params["k_list"])

    # Step 4: Build response
    response = _build_response(embedding_data, clustering_results, params)

    try:
        csv_path = _save_csv_to_cache(request_params, response)
        response["labels_csv"] = csv_path
    except Exception:
        # Không chặn pipeline nếu lưu CSV lỗi
        pass

    return response


def _run_preprocessing(params: Dict[str, Any]) -> Dict[str, Any]:
    """Run preprocessing pipeline with caching."""
    try:
        preprocessing_args = {
            "lam": params["lam"],
            "pca_dim": params["pca_dim"],
            "W": params["W"],
            "data_company": params["data_company"],
            "force_from_files": params["force_from_files"],
            "level_value": params["level_value"],
        }
        if params["year"] is not None:
            preprocessing_args["year"] = params["year"]

        E, pca_2d, taxcodes, sizes = run_preprocessing(**preprocessing_args)
        n_samples = int(E.shape[0])
        if n_samples == 0:
            raise RuntimeError("No data available after preprocessing")

        result = {"E": E, "pca_2d": pca_2d, "taxcodes": taxcodes, "sizes": sizes, "n_samples": n_samples}

        return result
    except Exception as e:
        if isinstance(e, RuntimeError):
            raise
        raise RuntimeError(f"Preprocessing failed: {str(e)}")


def _evaluate_clustering(embedding_data: Dict[str, Any], k_list: List[int]) -> Dict[str, Any]:
    """Evaluate clustering for all k values with caching."""
    E = embedding_data["E"]

    km_results, metrics_list = [], []

    for k in k_list:
        km = kmeans(E, k=k, n_init=10, max_iter=300, random_state=0)
        labels_arr = km["labels"]

        unique_lbls, counts = np.unique(labels_arr, return_counts=True)
        counts_by_label = {str(int(lbl)): int(cnt) for lbl, cnt in zip(unique_lbls.tolist(), counts.tolist())}

        m = {
            "k": int(k),
            "inertia": float(km.get("inertia", 0.0)),
            "n_iter": int(km.get("n_iter", -1)),
            "counts_by_label": counts_by_label,
            "silhouette": None,
            "calinski_harabasz": None,
            "davies_bouldin": None,
        }
        metrics_vals = compute_cluster_metrics(E, labels_arr)
        m.update(metrics_vals)

        metrics_list.append(m)
        km_results.append({"k": k, "km": km, "labels": labels_arr})

    best_idx = _select_best_k(metrics_list)
    return {"km_results": km_results, "metrics_list": metrics_list, "best_idx": best_idx}


def _select_best_k(metrics_list: List[Dict[str, Any]]) -> int:
    """Select best k by silhouette score, fallback to inertia."""
    sil_values = [mi.get("silhouette") for mi in metrics_list]
    valid_sil = [(i, s) for i, s in enumerate(sil_values) if isinstance(s, (int, float)) and np.isfinite(s)]
    if valid_sil:
        return max(valid_sil, key=lambda t: t[1])[0]

    inertias = [mi.get("inertia", float("inf")) for mi in metrics_list]
    try:
        return int(np.nanargmin(np.asarray(inertias, dtype=float)))
    except Exception:
        return 0


def _build_response(
    embedding_data: Dict[str, Any], clustering_results: Dict[str, Any], params: Dict[str, Any]
) -> Dict[str, Any]:
    """Build complete response with enrichment."""

    pca_2d, taxcodes, sizes, n_samples = (
        embedding_data["pca_2d"],
        embedding_data["taxcodes"],
        embedding_data["sizes"],
        embedding_data["n_samples"],
    )
    km_results, metrics_list, best_idx = (
        clustering_results["km_results"],
        clustering_results["metrics_list"],
        clustering_results["best_idx"],
    )

    best_k = int(km_results[best_idx]["k"])
    best_labels = km_results[best_idx]["labels"]

    companies_map, industry_by_index, chosen_ind_field, labels_csv_path = enrich_companies_data(
        taxcodes, sizes, best_labels, pca_2d, n_samples, best_k, params["industry_field_req"]
    )

    return {
        "dataset_id": params["dataset_id"],
        "level_value": params["level_value"],
        "best_k": int(best_k),
        "n_samples": len(companies_map),
        "companies": companies_map,
        "industryCodes": sorted(list({c for c in industry_by_index if c and c != "Unknown"})),
        "industry_field": chosen_ind_field,
        "metrics": metrics_list,
        "metrics_best": metrics_list[best_idx],
        "labels_csv": labels_csv_path,
    }

def _save_csv_to_cache(request_params: Dict[str, Any], response: Dict[str, Any]) -> str:
    """
    Save clustering result to CSV under cache/cluster/scale and return file path.
    Filename pattern: cluster_lvl{level_value}_k{bestK}_lam{lambda}_{timestamp}.csv
    """

    # Resolve project root (parent of 'src')
    this_file = Path(__file__).resolve()
    src_parent = next((p for p in this_file.parents if p.name == "src"), None)
    project_root = src_parent.parent if src_parent else Path.cwd()

    out_dir = project_root / "cache" / "cluster" 
    out_dir.mkdir(parents=True, exist_ok=True)

    # Level value (support list or single)
    lv = request_params.get("level_value")
    if isinstance(lv, (list, tuple)):
        level_value = "_".join(str(x) for x in lv) if lv else "NA"
    else:
        level_value = str(lv) if lv is not None else "NA"

    # k value: prefer best_k from response, fallback to request_params["k"]
    k_val = response.get("best_k", None)
    if k_val is None:
        k_req = request_params.get("k")
        if isinstance(k_req, (list, tuple)):
            # If list is provided, join for traceability
            k_val = "_".join(str(x) for x in k_req) if k_req else "NA"
        else:
            k_val = str(k_req) if k_req is not None else "NA"
    else:
        k_val = str(k_val)

    # lambda (accept either "lambda" or "lam")
    lam_raw = request_params.get("lambda", request_params.get("lam"))
    if lam_raw is None:
        lam_slug = "NA"
    else:
        try:
            lam_slug = f"{float(lam_raw):g}".replace(".", "p")
        except Exception:
            lam_slug = str(lam_raw).replace(".", "p")

    filename = f"cluster_lvl{level_value}_k{k_val}_lam{lam_slug}.csv"
    out_path = out_dir / filename

    companies: Dict[str, Dict[str, Any]] = response.get("companies", {}) or {}

    # Base columns
    base_fields = ["taxcode", "label", "size", "pca_x", "pca_y", "industryCode", "industryName", "industryPath"]

    # Collect extra keys present in company records
    extra_keys = set()
    for comp in companies.values():
        extra_keys.update(comp.keys())
    # Remove fields we map explicitly
    extra_keys.difference_update({"label", "size", "pca_V", "industryCode", "industryName", "industryPath"})
    # Final header
    fieldnames = base_fields + sorted(extra_keys)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for taxcode, comp in companies.items():
            row: Dict[str, Any] = {k: "" for k in fieldnames}
            row["taxcode"] = taxcode
            row["label"] = comp.get("label")
            row["size"] = comp.get("size")
            pca = comp.get("pca_V") or []
            row["pca_x"] = pca[0] if len(pca) > 0 else ""
            row["pca_y"] = pca[1] if len(pca) > 1 else ""
            row["industryCode"] = comp.get("industryCode", "")
            row["industryName"] = comp.get("industryName", "")
            row["industryPath"] = comp.get("industryPath", "")
            for k in extra_keys:
                row[k] = comp.get(k, "")
            writer.writerow(row)

    return str(out_path)
