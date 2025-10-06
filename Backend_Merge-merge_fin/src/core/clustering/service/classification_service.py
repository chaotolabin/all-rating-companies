"""
Company classification service - Handles KNN-based company classification.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from src.utils.logger import get_logger
from src.core.clustering.preprocessing import io as pp_io
from src.core.clustering.preprocessing.sector_trie import load_names_tree

# Try to import sklearn for classification
try:
    from sklearn.neighbors import KNeighborsClassifier
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

logger = get_logger(__name__)


def search_in_subtree(tree_node, target_id):
    if isinstance(tree_node, dict):
        if str(tree_node.get("unique_id", "")) == str(target_id):
            return True
        for key, value in tree_node.items():
            if key not in ("name", "unique_id"):
                if search_in_subtree(value, target_id):
                    return True
    return False

def classify_companies(
    companies: List[Dict[str, Any]], 
    k_neighbors: int = 5,
    names_tree_cache: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Classify companies using KNN models trained on sector data.
    
    Args:
        companies: List of company objects with sector_unique_id and features
        k_neighbors: Number of neighbors for KNN classification
        names_tree_cache: Optional cached names tree to avoid reloading
        
    Returns:
        Dictionary with classification results and statistics
        
    Raises:
        ValueError: For invalid input parameters
        RuntimeError: If sklearn is not available or processing fails
    """
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("sklearn is required for KNN classification")
    
    if not companies:
        raise ValueError("companies list is required")
    
    # Validate k parameter
    if not isinstance(k_neighbors, int) or k_neighbors <= 0:
        raise ValueError("k must be a positive integer")
    
    logger.info(f"Starting classification of {len(companies)} companies with k={k_neighbors}")
    
    # Prepare sector models
    sector_models = _prepare_sector_models(companies, k_neighbors)
    
    # Process each company
    results = []
    for i, company in enumerate(companies):
        result = _classify_single_company(company, sector_models, i + 1, names_tree_cache)
        results.append(result)
    
    # Generate summary statistics
    successful_predictions = sum(1 for r in results if r.get("cluster_label") != "Unknown")
    
    return {
        "total_companies": len(companies),
        "processed_companies": len(results),
        "successful_predictions": successful_predictions,
        "k_neighbors_used": k_neighbors,
        "companies": results
    }

def _prepare_sector_models(companies: List[Dict[str, Any]], k_neighbors: int) -> Dict[str, Dict[str, Any]]:
    """Prepare KNN models for each sector based on company features."""
    
    # Collect all feature names from companies
    all_feature_names = set()
    for company in companies:
        features = company.get("features", {})
        if isinstance(features, dict):
            all_feature_names.update(features.keys())
    
    if not all_feature_names:
        raise ValueError("No features found in companies")
    
    feature_columns = list(all_feature_names)
    logger.info(f"Detected features: {feature_columns}")
    
    # Non-feature columns to exclude from training
    non_feature_columns = {
        "taxcode", "sector_unique_id", "yearreport", 
        "length_report", "cluster_label", "score"
    }
    
    sector_models = {}
    embedding_dir = Path("data/all_data")
    
    logger.info("Preparing KNN models for each sector...")
    
    for sector in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T"]:
        embedding_file = embedding_dir / f"{sector}.csv"
        
        if not embedding_file.exists():
            continue
            
        try:
            df = pd.read_csv(embedding_file)
            
            # Filter features: remove non-feature columns
            available_features = [
                col for col in feature_columns 
                if col in df.columns and col not in non_feature_columns
            ]
            
            if not available_features or 'cluster_label' not in df.columns:
                logger.info(f"  - Sector {sector}: Missing required features or cluster_label")
                continue
            
            X_train = df[available_features].fillna(0)
            y_train = df["cluster_label"]
            
            # Train KNN model if we have sufficient data
            if len(X_train) > 0 and len(set(y_train)) > 1:
                # Ensure k doesn't exceed number of samples
                actual_k = min(k_neighbors, len(X_train))
                knn = KNeighborsClassifier(n_neighbors=actual_k)
                knn.fit(X_train, y_train)
                
                sector_models[sector] = {
                    'model': knn,
                    'features': available_features,
                    'training_size': len(X_train),
                    'k_used': actual_k
                }
                
                logger.info(f"  - Sector {sector}: Trained with {len(X_train)} samples, {len(available_features)} features, k={actual_k}")
            else:
                logger.info(f"  - Sector {sector}: Insufficient data for training")
                
        except Exception as e:
            logger.warning(f"  - Sector {sector}: Error loading data - {str(e)}")
    
    logger.info(f"Successfully prepared {len(sector_models)} sector models")
    return sector_models
    
def _classify_single_company(
    company: Dict[str, Any], 
    sector_models: Dict[str, Dict[str, Any]], 
    company_index: int,
    names_tree_cache: Optional[Dict] = None
) -> Dict[str, Any]:
    """Classify a single company."""
    
    result_company = dict(company)
    
    # Step 1: Determine sector from sector_unique_id
    sector_unique_id = company.get("sector_unique_id")
    if not sector_unique_id:
        result_company["sector"] = "Unknown"
        result_company["cluster_label"] = "Unknown"
        result_company["error"] = "Missing sector_unique_id"
        return result_company
    
    sector = _get_sector_from_sector_unique_id(str(sector_unique_id), names_tree_cache)
    result_company["sector"] = sector
    
    # Step 2: Extract features from company
    company_features_dict = company.get("features", {})
    if not isinstance(company_features_dict, dict):
        result_company["cluster_label"] = "Unknown"
        result_company["error"] = "Invalid features format (must be dict)"
        return result_company
    
    # Step 3: Predict cluster if model is available for this sector
    if sector in sector_models:
        try:
            model_info = sector_models[sector]
            knn = model_info['model']
            available_features = model_info['features']
            
            # Prepare features from company data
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
                logger.info(f"  Company {company_index}: Sector {sector}, Cluster {predicted_cluster}")
            else:
                result_company["cluster_label"] = "Unknown"
                result_company["error"] = "Feature dimension mismatch"
                
        except Exception as e:
            result_company["cluster_label"] = "Unknown" 
            result_company["error"] = f"Classification error: {str(e)}"
    else:
        result_company["cluster_label"] = "Unknown"
        result_company["error"] = f"No trained model available for sector {sector}"
    
    return result_company
def _get_sector_from_sector_unique_id(sector_unique_id: str, names_tree_cache: Optional[Dict] = None) -> str:
    """Convert sector_unique_id to sector name (A, B, C, ...)."""
    try:
        sector_unique_id = str(sector_unique_id).strip()
        if not sector_unique_id:
            return "Unknown"
            
        # Read company_matching.jsonl to find matching entry
        for item in pp_io.iter_jsonl(pp_io.company_matching_jsonl_path()):
            stored_sector_id = str(item.get("sector_id", "")).strip()
            if stored_sector_id == sector_unique_id:
                # Get first matches path
                matches = item.get("matches", [])
                if matches and isinstance(matches, list) and len(matches) > 0:
                    first_match = str(matches[0]).strip()
                    if first_match and "-" in first_match:
                        # Extract first character from path (e.g., "A-1-11-111" -> "A")
                        sector_letter = first_match.split("-")[0]
                        if sector_letter and sector_letter.isalpha():
                            return sector_letter.upper()
                    elif first_match and first_match.isalpha():
                        # Case with single character (e.g., "A")
                        return first_match.upper()
        
        # Fallback: search by unique_id in names tree
        if names_tree_cache is None:
            names_tree_cache = load_names_tree(pp_io.names_json_path())
        
        names_tree = names_tree_cache
        for sector_key, sector_data in names_tree.items():
            if isinstance(sector_data, dict):
                if str(sector_data.get("unique_id", "")) == sector_unique_id:
                    return sector_key
                    
                # Search in subtrees
                if search_in_subtree(sector_data, sector_unique_id):
                    return sector_key
        
        return "Unknown"
        
    except Exception as e:
        logger.error(f"Error in _get_sector_from_sector_unique_id: {e}")
        return "Unknown"