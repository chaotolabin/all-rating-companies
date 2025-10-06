"""
Main Flask routes for the unified backend service.
Combines clustering and tiering endpoints from both backend_cluster and backend_tier.
"""

from __future__ import annotations

from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from src.config import config

from src.core.clustering.service.clustering_service import run_clustering
from src.core.clustering.service.classification_service import classify_companies

from src.core.tiering.services.tiers import compute_tiers_all, compute_tiers_sector
from src.core.tiering.services.scorer import score_companies
from src.utils.logger import get_logger, setup_logging

# Initialize logging based on config flags
setup_logging(file_logger=config.file_logger, log_dir=config.log_dir, filename=config.log_filename)
logger = get_logger(__name__, file_logger=config.file_logger, log_dir=config.log_dir, filename=config.log_filename)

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
    
        try:
            # Delegate all business logic to clustering service
            result = run_clustering(body)
            return jsonify(result)
            
        except ValueError as e:
            # Input validation errors (400 Bad Request)
            logger.warning(f"Validation error in cluster/run: {e}")
            return jsonify({"error": str(e)}), 400
            
        except RuntimeError as e:
            # Processing errors like no data after preprocessing (422 Unprocessable Entity)
            logger.error(f"Processing error in cluster/run: {e}")
            return jsonify({"error": str(e)}), 422
            
        except Exception as e:
            # Unexpected internal errors (500 Internal Server Error)
            logger.error(f"Unexpected error in cluster/run: {e}")
            return jsonify({"error": "Internal server error"}), 500


    @app.post("/classify/companies")
    def classify_companies_route():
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
        body = request.get_json(silent=True) or {}
    
        try:
            companies = body.get("companies", [])
            k_neighbors = body.get("k", 5)
            
            # Delegate all business logic to classification service
            result = classify_companies(companies, k_neighbors)
            return jsonify(result)
            
        except ValueError as e:
            # Input validation errors (400 Bad Request)
            logger.warning(f"Validation error in classify/companies: {e}")
            return jsonify({"error": str(e)}), 400
            
        except RuntimeError as e:
            # Processing errors like sklearn unavailable (422 Unprocessable Entity)
            logger.error(f"Processing error in classify/companies: {e}")
            return jsonify({"error": str(e)}), 422
            
        except Exception as e:
            # Unexpected internal errors (500 Internal Server Error)
            logger.error(f"Unexpected error in classify/companies: {e}")
            return jsonify({"error": "Internal server error"}), 500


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