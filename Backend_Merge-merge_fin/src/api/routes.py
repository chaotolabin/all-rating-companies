"""
Main Flask routes for the unified backend service.
Combines clustering and tiering endpoints from both backend_cluster and backend_tier.
"""

from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from src.config import config
from src.core.clustering.service import kmeans_service as core_kmeans
from src.core.clustering.service.kmeans_service import KMeansService
from src.core.clustering.service.metrics_service import MetricsService
from src.core.clustering.pre_processing import run_pipeline
from src.core.clustering.pre_processing import io as pp_io
from src.core.clustering.pre_processing.get_base_data import get_ma_nganh
from src.core.clustering.pre_processing.sector_filter import collect_sector_keys
from src.core.clustering.data_structure.sector_trie import load_names_tree

from src.core.tiering.services.tiers import compute_tiers_all, compute_tiers_sector
from src.core.tiering.services.scorer import score_companies
from src.infra.exporters.csv_exporter import CSVExporter
from src.infra.exporters.json_exporter import JSONExporter
from src.infra.storage.csv_reader import CSVReader
from src.infra.storage.file_storage import FileStorage
from src.utils.logger import get_logger, setup_logging
from src.utils.validators import RequestValidator

try:
    from sklearn.neighbors import KNeighborsClassifier

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Initialize logging based on config flags
setup_logging(file_logger=config.file_logger, log_dir=config.log_dir, filename=config.log_filename)
logger = get_logger(__name__, file_logger=config.file_logger, log_dir=config.log_dir, filename=config.log_filename)


def _process_file_and_respond(
    file, feature, algorithm, output_format, pipeline_service, csv_exporter, file_storage, temp_path=None
):
    """Helper function to process file and return response."""
    try:
        # Save temporary file if not provided
        if temp_path is None:
            filename = file.filename
            temp_path = file_storage.save_temp(filename, file.read())

        # Process the file
        items = pipeline_service.process_single_feature(temp_path, feature, algorithm)

        if output_format.lower() == "csv":
            csv_text = csv_exporter.to_csv_str(
                items,
                fieldnames=[
                    "taxcode",
                    "sector_unique_id",
                    feature,
                    f"{feature}_normalized",
                    "cluster_label",
                ],
            )
            return Response(csv_text, content_type="text/csv; charset=utf-8")

        return jsonify({"items": items})

    finally:
        # Clean up temporary file
        if temp_path:
            try:
                Path(temp_path).unlink()
            except Exception:
                pass


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    CORS(app)

    # Initialize services
   
    #compute_cluster_metrics = metrics_service.compute_cluster_metrics
    

    @app.route("/meta", methods=["GET"])
    def meta():
        """Health check endpoint."""
        return jsonify({"status": "ok", "service": "unified-backend"})

    @app.post("/cluster/run")
    def cluster():
        body = request.get_json(silent=True) or {}

        # k can be a single int or a list of ints
        k_raw = body.get("k")
        k_list: List[int] = []
        if isinstance(k_raw, (list, tuple)):
            try:
                k_list = [int(x) for x in k_raw if int(x) > 0]
            except Exception:
                return jsonify({"error": "'k' list must contain positive integers"}), 400
            if not k_list:
                return jsonify({"error": "'k' list must not be empty"}), 400
        else:
            try:
                k_single = int(k_raw)
                if k_single <= 0:
                    raise ValueError
                k_list = [k_single]
            except Exception:
                return jsonify({"error": "'k' must be a positive integer or a list of them"}), 400

        # optional params
        lam_raw = body.get("lambda", body.get("lam", 11.3))
        try:
            lam = float(lam_raw)
        except Exception:
            return jsonify({"error": "'lambda' must be a number"}), 400

        try:
            pca_dim = int(body.get("pca_dim", 128))
        except Exception:
            return jsonify({"error": "'pca_dim' must be an integer"}), 400
        if not (2 <= pca_dim <= 1024):
            return jsonify({"error": "'pca_dim' must be in [2, 1024]"}), 400

        W = body.get("W")
        if W is not None:
            try:
                W = np.asarray(W, dtype=float)
            except Exception:
                return jsonify({"error": "'W' must be a list of numbers"}), 400

        force_from_files = bool(body.get("force_from_files", True))
        dataset_id = str(body.get("dataset_id", "default"))

        # data_company: expect list of taxcodes or dicts; pass through as-is
        data_company = body.get("data_company")
        # level_value: list of sector ids to filter companies by their industry subtree
        level_value = body.get("level_value")
        if isinstance(level_value, (str, bytes)):
            level_value = [str(level_value)]
        if not isinstance(level_value, list):
            level_value = None
        # treat empty list as selecting all (no filter)
        if isinstance(level_value, list) and len(level_value) == 0:
            level_value = None

        # Optional explicit industry field from CSV
        industry_field_req = body.get("industry_field")

        # Optional year filter support in pipeline
        year = None
        try:
            if body.get("year") is not None:
                year = int(body.get("year"))
        except Exception:
            year = None

        try:
            # Step 1+2: preprocessing
            if year is None:
                E, pca_2d, taxcodes, sizes = run_pipeline.run_preprocessing(
                    lam=lam,
                    pca_dim=pca_dim,
                    W=W,
                    data_company=data_company,
                    force_from_files=force_from_files,
                    level_value=level_value,
                )
            else:
                E, pca_2d, taxcodes, sizes = run_pipeline.run_preprocessing(
                    lam=lam,
                    pca_dim=pca_dim,
                    W=W,
                    data_company=data_company,
                    force_from_files=force_from_files,
                    level_value=level_value,
                    year=year,
                )
            pca_V = pca_2d  # 2D PCA for visualization/client usage

            n_samples = int(E.shape[0])
            if n_samples == 0:
                return jsonify({"error": "No data available after preprocessing"}), 422

            # Step 3: evaluate clustering for provided k values
            km_results: List[Dict[str, Any]] = []
            metrics_list: List[Dict[str, Any]] = []
            for k in k_list:
                km = core_kmeans.kmeans(E, k=k, n_init=10, max_iter=300, random_state=0)
                labels_arr = km["labels"]
                unique_lbls, counts = np.unique(labels_arr, return_counts=True)
                counts_by_label: Dict[str, int] = {str(int(lbl)): int(cnt) for lbl, cnt in zip(unique_lbls.tolist(), counts.tolist())}
                m: Dict[str, Any] = {
                    "k": int(k),
                    "inertia": float(km.get("inertia", 0.0)),
                    "n_iter": int(km.get("n_iter", -1)),
                    "counts_by_label": counts_by_label,
                    "silhouette": None,
                    "calinski_harabasz": None,
                    "davies_bouldin": None,
                }
                # compute metrics via shared helper
                metrics_vals = compute_cluster_metrics(E, labels_arr)
                m.update(metrics_vals)
                metrics_list.append(m)
                km_results.append({"k": k, "km": km, "labels": labels_arr})

            # choose best k by max silhouette; fallback to min inertia
            best_idx = 0
            sil_values = [mi.get("silhouette") for mi in metrics_list]
            valid_sil = [(i, s) for i, s in enumerate(sil_values) if isinstance(s, (int, float)) and np.isfinite(s)]
            if valid_sil:
                best_idx = max(valid_sil, key=lambda t: t[1])[0]
            else:
                inertias = [mi.get("inertia", float("inf")) for mi in metrics_list]
                try:
                    best_idx = int(np.nanargmin(np.asarray(inertias, dtype=float)))
                except Exception:
                    best_idx = 0

            best_k = int(k_list[best_idx])
            best_labels = km_results[best_idx]["labels"]

            # Build companies map from CSV (optional enrichment)
            rows = pp_io.read_csv_rows(pp_io.company_csv_path())
            companies_map: Dict[str, Any] = {}
            industry_by_index: List[str] = ["Unknown"] * n_samples
            chosen_ind_field: Optional[str] = None
            labels_csv_path: Optional[str] = None
            if rows:
                # Load sector names tree and matching map once
                names_tree = load_names_tree(pp_io.names_json_path())
                match_map: Dict[str, List[str]] = {}
                for item in pp_io.iter_jsonl(pp_io.company_matching_jsonl_path()) or []:
                    tax = str(item.get("taxcode", "")).strip()
                    paths = [str(m).strip() for m in (item.get("matches") or []) if str(m).strip()]
                    if tax and paths:
                        match_map[tax] = paths
                fnames = list(rows[0].keys())
                lower = [f.lower() for f in fnames]
                tax_field: Optional[str] = None
                ind_field: Optional[str] = None
                try:
                    tax_field = fnames[lower.index("taxcode")]
                except ValueError:
                    for f, lf in zip(fnames, lower):
                        if "tax" in lf:
                            tax_field = f
                            break
                if industry_field_req:
                    try:
                        idx = lower.index(str(industry_field_req).lower())
                        ind_field = fnames[idx]
                    except ValueError:
                        ind_field = None
                if not ind_field:
                    for cand in ("industrycode", "industry_code", "industry", "ma_nganh", "nganh", "sector_code", "sectorcode", "sector"):
                        if cand in lower:
                            ind_field = fnames[lower.index(cand)]
                            break
                chosen_ind_field = ind_field

                if tax_field is not None:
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
                        comp["pca_V"] = [float(pca_V[i, 0]), float(pca_V[i, 1])] if pca_V.shape[1] >= 2 else []
                        try:
                            comp["size"] = float(sizes_list[i])
                        except Exception:
                            comp["size"] = 0.0
                        # Derive industry code/name from the best matched sector key in company_matching.jsonl
                        sector_keys = match_map.get(key) or []
                        best_sector_key = None
                        if sector_keys:
                            # pick deepest (most specific) path
                            best_sector_key = max(sector_keys, key=lambda s: s.count("-") + 1)
                        ind_code = "Unknown"
                        ind_name = ""
                        if best_sector_key:
                            toks = [t for t in best_sector_key.split("-") if t]
                            # traverse names_tree to get the node name
                            node = names_tree
                            for tok in toks:
                                nxt = node.get(tok)
                                if not isinstance(nxt, dict):
                                    nxt = None
                                    break
                                node = nxt
                            if isinstance(node, dict):
                                ind_name = str(node.get("name", "")) or ind_name
                        # authoritative industryCode via get_base_data.get_ma_nganh
                        try:
                            ind_code = get_ma_nganh(key) or ind_code
                        except Exception:
                            pass
                        comp["industryCode"] = ind_code if ind_code else "Unknown"
                        comp["industryName"] = ind_name or "Unknown"
                        comp["industryPath"] = (best_sector_key or comp["industryCode"] or "Unknown")
                        # For response.industryCodes we aggregate by top-level industryCode
                        industry_by_index[i] = comp["industryCode"] or "Unknown"
                        companies_map[key] = comp

                    # Export CSV: original rows participating in clustering with assigned labels
                    try:
                        out_fields = list(fnames)
                        if "label" not in out_fields:
                            out_fields.append("label")
                        out_rows: List[Dict[str, Any]] = []
                        for i, t in enumerate(tax_list):
                            key = str(t)
                            r = index_rows.get(key)
                            if r is None:
                                continue
                            row = dict(r)
                            row["label"] = int(best_labels[i])
                            out_rows.append(row)
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        out_path = pp_io.base_dir() / f"cluster_labels_k{int(best_k)}_{ts}.csv"
                        with out_path.open("w", encoding="utf-8", newline="") as f:
                            writer = csv.DictWriter(f, fieldnames=out_fields)
                            writer.writeheader()
                            writer.writerows(out_rows)
                        labels_csv_path = str(out_path)
                    except Exception:
                        labels_csv_path = None

            # Build response
            metrics_best = metrics_list[best_idx]
            resp: Dict[str, Any] = {
                "dataset_id": dataset_id,
                "level_value": level_value,
                "best_k": int(best_k),
                "n_samples": len(companies_map),
                "companies": companies_map,
                "industryCodes": sorted(list({c for c in industry_by_index if c and c != "Unknown"})),
                "industry_field": chosen_ind_field,
                "metrics": metrics_list,
                "metrics_best": metrics_best,
                "labels_csv": labels_csv_path,
            }

            return jsonify(resp)

        except Exception as exc:
            return jsonify({"error": str(exc)}), 500


    def get_sector_from_sector_unique_id(sector_unique_id: str) -> str:
        """
        Chuyển đổi sector_unique_id thành sector name (A, B, C, ...) 
        bằng cách sử dụng company_matching.jsonl để tìm matches path
        """
        try:
            sector_unique_id = str(sector_unique_id).strip()
            if not sector_unique_id:
                return "Unknown"
                
            # Đọc company_matching.jsonl để tìm entry có sector_id khớp
            for item in pp_io.iter_jsonl(pp_io.company_matching_jsonl_path()):
                stored_sector_id = str(item.get("sector_id", "")).strip()
                if stored_sector_id == sector_unique_id:
                    # Lấy matches path đầu tiên
                    matches = item.get("matches", [])
                    if matches and isinstance(matches, list) and len(matches) > 0:
                        first_match = str(matches[0]).strip()
                        if first_match and "-" in first_match:
                            # Lấy ký tự đầu tiên của path (ví dụ: "A-1-11-111" -> "A")
                            sector_letter = first_match.split("-")[0]
                            if sector_letter and sector_letter.isalpha():
                                return sector_letter.upper()
                        elif first_match and first_match.isalpha():
                            # Trường hợp chỉ có 1 ký tự (ví dụ: "A")
                            return first_match.upper()
            
            # Fallback: thử tìm theo unique_id trong names tree (cách cũ)
            names_tree = load_names_tree(pp_io.names_json_path())
            for sector_key, sector_data in names_tree.items():
                if isinstance(sector_data, dict):
                    if str(sector_data.get("unique_id", "")) == sector_unique_id:
                        return sector_key
                        
                    # Duyệt các level con
                    def search_in_subtree(tree_node, target_id):
                        if isinstance(tree_node, dict):
                            if str(tree_node.get("unique_id", "")) == str(target_id):
                                return True
                            for key, value in tree_node.items():
                                if key != "name" and key != "unique_id":
                                    if search_in_subtree(value, target_id):
                                        return True
                        return False
                    
                    if search_in_subtree(sector_data, sector_unique_id):
                        return sector_key
            
            return "Unknown"
        except Exception as e:
            print(f"Error in get_sector_from_sector_unique_id: {e}")
            return "Unknown"


    @app.post("/classify/companies")
    def classify_companies():
        """
        API để phân loại danh sách doanh nghiệp.
        
        Input: 
        - companies: list các doanh nghiệp với đầy đủ thông tin
        Mỗi company object có:
        - sector_unique_id: để xác định sector
        - features: dict chứa các feature values
        - các trường khác (tùy chọn)
        - k: số neighbors cho KNN (default=5)
        
        Output:
        - companies với thêm thông tin sector và cluster
        """
        if not SKLEARN_AVAILABLE:
            return jsonify({"error": "sklearn is required for KNN classification"}), 500
        
        try:
            body = request.get_json(silent=True) or {}
            companies = body.get("companies", [])
            k_neighbors = body.get("k", 5)  # Default k=5
            
            # Validate k parameter
            try:
                k_neighbors = int(k_neighbors)
                if k_neighbors <= 0:
                    return jsonify({"error": "k must be a positive integer"}), 400
            except (ValueError, TypeError):
                return jsonify({"error": "k must be a positive integer"}), 400
            
            if not companies:
                return jsonify({"error": "companies list is required"}), 400
            
            results = []
            
            # Load embedding data để train KNN (chứa features và cluster labels)
            embedding_dir = Path("data/clustered_data")
            sector_models = {}  # Cache trained KNN models cho từng sector
            
            # Collect tất cả features từ companies để chuẩn bị models
            all_feature_names = set()
            for company in companies:
                features = company.get("features", {})
                if isinstance(features, dict):
                    all_feature_names.update(features.keys())
            
            if not all_feature_names:
                return jsonify({"error": "No features found in companies"}), 400
            
            feature_columns = list(all_feature_names)
            print(f"Detected features: {feature_columns}")
            print(f"Using k={k_neighbors} neighbors for KNN")
            
            # Định nghĩa các trường không phải features (sẽ bị loại bỏ khỏi training)
            non_feature_columns = {"taxcode", "sector_unique_id", "yearreport", "length_report", "cluster_label", "score"}
            
            # Prepare KNN models cho từng sector
            print("Preparing KNN models for each sector...")
            for sector in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T"]:
                embedding_file = embedding_dir / f"{sector}.csv"
                if embedding_file.exists():
                    try:
                        df = pd.read_csv(embedding_file)
                        
                        # Lọc features: loại bỏ các trường không phải features
                        available_features = [col for col in feature_columns 
                                            if col in df.columns and col not in non_feature_columns]
                        
                        if available_features and 'cluster_label' in df.columns:
                            X_train = df[available_features].fillna(0)
                            y_train = df["cluster_label"]
                            
                            # Train KNN model cho sector này với k được chỉ định
                            if len(X_train) > 0 and len(set(y_train)) > 1:
                                # Đảm bảo k không vượt quá số samples
                                actual_k = min(k_neighbors, len(X_train))
                                knn = KNeighborsClassifier(n_neighbors=actual_k)
                                knn.fit(X_train, y_train)
                                sector_models[sector] = {
                                    'model': knn,
                                    'features': available_features,
                                    'training_size': len(X_train),
                                    'k_used': actual_k
                                }
                                print(f"  - Sector {sector}: Trained with {len(X_train)} samples, {len(available_features)} features, k={actual_k}")
                            else:
                                print(f"  - Sector {sector}: Insufficient data for training")
                        else:
                            print(f"  - Sector {sector}: Missing required features or cluster_label")
                    except Exception as e:
                        print(f"  - Sector {sector}: Error loading data - {str(e)}")
            
            print(f"Successfully prepared {len(sector_models)} sector models")
            
            # Process từng company
            print(f"Processing {len(companies)} companies...")
            for i, company in enumerate(companies):
                result_company = dict(company)
                
                # Bước 1: Xác định sector từ sector_unique_id
                sector_unique_id = company.get("sector_unique_id")
                if not sector_unique_id:
                    result_company["sector"] = "Unknown"
                    result_company["cluster_label"] = "Unknown"
                    result_company["error"] = "Missing sector_unique_id"
                    results.append(result_company)
                    continue
                
                sector = get_sector_from_sector_unique_id(str(sector_unique_id))
                result_company["sector"] = sector
                
                # Bước 2: Lấy features từ company
                company_features_dict = company.get("features", {})
                if not isinstance(company_features_dict, dict):
                    result_company["cluster_label"] = "Unknown"
                    result_company["error"] = "Invalid features format (must be dict)"
                    results.append(result_company)
                    continue
                
                # Bước 3: Nếu có trained model cho sector này, predict cluster
                if sector in sector_models:
                    try:
                        model_info = sector_models[sector]
                        knn = model_info['model']
                        available_features = model_info['features']
                        
                        # Chuẩn bị features từ company data
                        company_features = []
                        
                        for feature in available_features:
                            value = company_features_dict.get(feature)
                            if value is not None:
                                try:
                                    company_features.append(float(value))
                                except (ValueError, TypeError):
                                    company_features.append(0.0)
                            else:
                                company_features.append(0.0)
                        
                        # Predict cluster using trained KNN model
                        if len(company_features) == len(available_features):
                            predicted_cluster = knn.predict([company_features])[0]
                            
                            result_company["cluster_label"] = int(predicted_cluster)
                            
                            print(f"  Company {i+1}: Sector {sector}, Cluster {predicted_cluster}")
                        else:
                            result_company["cluster_label"] = "Unknown"
                            result_company["error"] = "Feature dimension mismatch"
                            
                    except Exception as e:
                        result_company["cluster_label"] = "Unknown" 
                        result_company["error"] = f"Classification error: {str(e)}"
                else:
                    result_company["cluster_label"] = "Unknown"
                    result_company["error"] = f"No trained model available for sector {sector}"
                
                results.append(result_company)
            
            # Tạo summary statistics
            successful_predictions = sum(1 for r in results if r.get("cluster_label") != "Unknown")
            
            return jsonify({
                "total_companies": len(companies),
                "processed_companies": len(results),
                "successful_predictions": successful_predictions,
                "k_neighbors_used": k_neighbors,
                "companies": results
            })
            
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500


    @app.route("/tiers/all", methods=["POST"])
    def tiers_all():
        """Compute tiers for all data. Supports indicator as string or list spec."""
        body = request.get_json(silent=True) or {}
        
        # Extract parameters
        indicators = body.get("indicators")  # List[str] - required
        weights = body.get("weights")  # Optional[List[float]]
        k = int(body.get("k", 8))
        algorithm = body.get("algorithm")
        epsilon = body.get("epsilon")
        min_samples = body.get("min_samples")
        # Accept both 'bandwidth' and legacy misspelling 'brandwidth'
        bandwidth = body.get("bandwidth") if body.get("bandwidth") is not None else body.get("brandwidth")
        
        # Validation
        if not indicators:
            return jsonify({"error": "indicators parameter is required"}), 400
        
        if not isinstance(indicators, list):
            return jsonify({"error": "indicators must be a list"}), 400
        
        if weights and len(weights) != len(indicators):
            return jsonify({"error": "weights length must match indicators length"}), 400
        
        try:
            # Call backend tiering service
            result = compute_tiers_all(
                indicators=indicators,
                weights=weights,
                k=k,
                algorithm=algorithm,
                eps=epsilon,
                min_samples=min_samples,
                bandwidth=bandwidth
            )
            
            # Format response
            response = {
                "indicators": indicators,
                "weights": weights,
                "algorithm": algorithm,
                "k": k,
                "tier_labels": result.get("tier_labels", []),
                "boundaries": result.get("boundaries", []),
                "success": True,
                "metadata": result.get("metadata", {})
            }
            
            return jsonify(response)
            
        except Exception as e:
            logger.error(f"Error in tiers_all: {e}")
            return jsonify({"error": str(e)}), 500

    @app.route("/tiers/cluster", methods=["POST"])
    def tiers_cluster():
        """Compute tiers for a sector with optional cluster_label."""
        body = request.get_json(silent=True) or {}
        
        # Extract parameters
        sector = body.get("sector")  # str - required
        indicators = body.get("indicators")  # List[str] - required
        weights = body.get("weights")  # Optional[List[float]]
        cluster_label = body.get("cluster_label")  # Optional[int]
        k = int(body.get("k", 8))
        algorithm = body.get("algorithm")
        epsilon = body.get("epsilon")
        min_samples = body.get("min_samples")
        # Accept both 'bandwidth' and legacy misspelling 'brandwidth'
        bandwidth = body.get("bandwidth") if body.get("bandwidth") is not None else body.get("brandwidth")
        
        # Validation
        if not sector:
            return jsonify({"error": "sector parameter is required"}), 400
        
        if not indicators:
            return jsonify({"error": "indicators parameter is required"}), 400
        
        if not isinstance(indicators, list):
            return jsonify({"error": "indicators must be a list"}), 400
        
        if weights and len(weights) != len(indicators):
            return jsonify({"error": "weights length must match indicators length"}), 400
        
        if cluster_label is not None:
            try:
                cluster_label = int(cluster_label)
            except (ValueError, TypeError):
                return jsonify({"error": "cluster_label must be an integer"}), 400
        
        try:
            # Call backend tiering service
            result = compute_tiers_sector(
                sector=sector,
                indicators=indicators,
                weights=weights,
                cluster_label=cluster_label,
                k=k,
                algorithm=algorithm,
                eps=epsilon,
                min_samples=min_samples,
                bandwidth=bandwidth
            )
            
            # Format response
            response = {
                "sector": sector,
                "indicators": indicators,
                "weights": weights,
                "cluster_label": cluster_label,
                "algorithm": algorithm,
                "k": k,
                "tier_labels": result.get("tier_labels", []),
                "boundaries": result.get("boundaries", []),
                "success": True,
                "metadata": result.get("metadata", {})
            }
            
            return jsonify(response)
            
        except Exception as e:
            logger.error(f"Error in tiers_cluster: {e}")
            return jsonify({"error": str(e)}), 500

    @app.route("/indicator", methods=["GET"])
    def get_indicators():
        """Get list of available indicators."""
        indicators = {}
        for feature in config.features_for_all + config.features_for_cluster:
            indicators[feature] = config.FEATURE_MAPPING.get(feature, feature)

        return jsonify({"indicators": indicators})

    @app.route("/score", methods=["POST"])
    def score_companies_route():
        """
        Score companies by converting feature values to tier labels.
        
        Accepts input in multiple formats:
        1. Direct array of companies: [{"taxcode": "...", "features": {...}, ...}, ...]
        2. Output from /classify/companies: {"companies": [...], "total_companies": 1, ...}
        3. External input with companies array: {"companies": [...], "other_metadata": "..."}
        """
        body = request.get_json(silent=True)
        if body is None:
            return jsonify({"error": "Invalid or empty JSON"}), 400

        # Normalize input - handle multiple input formats
        items = None

        if isinstance(body, list):
            # Format 1: Direct array of companies
            items = body
        elif isinstance(body, dict):
            # Check if it's output from /classify/companies or external input
            if "companies" in body:
                # Format 2 & 3: Has companies array (from /classify/companies or external)
                items = body["companies"]
            else:
                # Format 1: Single company object
                items = [body]

        if not isinstance(items, list) or not items:
            return jsonify({
                "error": "Body must contain non-empty array of companies. "
                "Supported formats: [company1, company2, ...] or "
                '{"companies": [company1, company2, ...]}'
            }), 400

        try:
            # companies payload uses indicators + optional weights per your spec
            scored = score_companies(items)
            
            # Format response - return only companies with non-null scores
            response = {
                "total_companies": len(items),
                "scored_companies": len(scored),
                "companies": scored
            }
            
            return jsonify(response)
            
        except Exception as e:
            logger.error(f"Error in score_companies: {e}")
            return jsonify({"error": str(e)}), 500

    return app
