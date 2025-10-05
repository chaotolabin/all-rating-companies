"""
API request and response schemas.
Defines data structures for API validation and documentation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union


@dataclass
class ClusteringRequest:
    """Request schema for clustering endpoint."""

    k: Union[int, List[int]]
    lambda_: Optional[float] = 11.3
    pca_dim: Optional[int] = 128
    W: Optional[List[float]] = None
    data_company: Optional[List[Dict[str, Any]]] = None
    level_value: Optional[List[str]] = None
    year: Optional[int] = None
    dataset_id: Optional[str] = "default"
    industry_field: Optional[str] = None
    force_from_files: Optional[bool] = True


@dataclass
class CompanyFeatures:
    """Company features schema."""

    STD_RTD71: Optional[float] = None
    empl_qtty: Optional[float] = None
    STD_RTD1: Optional[float] = None
    # Add other feature fields as needed


@dataclass
class Company:
    """Company data schema."""

    taxcode: str
    sector_unique_id: Optional[str] = None
    features: Optional[Dict[str, float]] = None
    yearreport: Optional[int] = None
    length_report: Optional[int] = None
    sector: Optional[str] = None
    cluster_label: Optional[int] = None


@dataclass
class ClassificationRequest:
    """Request schema for classification endpoint."""

    companies: List[Company]
    k: Optional[int] = 5


@dataclass
class ClassificationResponse:
    """Response schema for classification endpoint."""

    total_companies: int
    processed_companies: int
    successful_predictions: int
    k_neighbors_used: int
    companies: List[Company]


@dataclass
class ScoringRequest:
    """Request schema for scoring endpoint."""

    companies: List[Company]


@dataclass
class TierRange:
    """Tier range schema."""

    tier: str
    count: int
    range: List[Union[float, str]]


@dataclass
class TiersRequest:
    """Request schema for tiers endpoint."""

    folder: Optional[str] = None
    indicator: str
    k: Optional[int] = 8
    sector: Optional[str] = None
    group_label: Optional[int] = None


@dataclass
class TiersResponse:
    """Response schema for tiers endpoint."""

    indicator: str
    method: Dict[str, str]
    tiers: List[TierRange]
    sector: Optional[str] = None
    group_label: Optional[int] = None


@dataclass
class ProcessingRequest:
    """Request schema for processing endpoint."""

    feature: Optional[str] = "STD_RTD71"
    algorithm: Optional[str] = "kmeans"
    format: Optional[str] = "json"


@dataclass
class ErrorResponse:
    """Error response schema."""

    error: str
    detail: Optional[str] = None


@dataclass
class HealthResponse:
    """Health check response schema."""

    status: str
    service: str


# Helper functions for validation
def validate_clustering_request(data: Dict[str, Any]) -> ClusteringRequest:
    """Validate and convert clustering request data."""
    return ClusteringRequest(
        k=data.get("k"),
        lambda_=data.get("lambda", data.get("lam", 11.3)),
        pca_dim=data.get("pca_dim", 128),
        W=data.get("W"),
        data_company=data.get("data_company"),
        level_value=data.get("level_value"),
        year=data.get("year"),
        dataset_id=data.get("dataset_id", "default"),
        industry_field=data.get("industry_field"),
        force_from_files=data.get("force_from_files", True),
    )


def validate_classification_request(data: Dict[str, Any]) -> ClassificationRequest:
    """Validate and convert classification request data."""
    companies_data = data.get("companies", [])
    companies = [
        Company(
            taxcode=company.get("taxcode", ""),
            sector_unique_id=company.get("sector_unique_id"),
            features=company.get("features", {}),
            yearreport=company.get("yearreport"),
            length_report=company.get("length_report"),
            sector=company.get("sector"),
            cluster_label=company.get("cluster_label"),
        )
        for company in companies_data
    ]

    return ClassificationRequest(companies=companies, k=data.get("k", 5))


def validate_scoring_request(data: Union[List[Dict], Dict[str, Any]]) -> ScoringRequest:
    """Validate and convert scoring request data."""
    if isinstance(data, list):
        companies_data = data
    elif isinstance(data, dict) and "companies" in data:
        companies_data = data["companies"]
    else:
        companies_data = [data] if isinstance(data, dict) else []

    companies = [
        Company(
            taxcode=company.get("taxcode", ""),
            sector_unique_id=company.get("sector_unique_id"),
            features=company.get("features", {}),
            yearreport=company.get("yearreport"),
            length_report=company.get("length_report"),
            sector=company.get("sector"),
            cluster_label=company.get("cluster_label"),
        )
        for company in companies_data
    ]

    return ScoringRequest(companies=companies)
