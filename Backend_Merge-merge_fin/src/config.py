"""
Configuration module for the unified backend service.
Contains all configuration constants, feature mappings, and default settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Optional, Union

# Base directory configuration
BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH: str = str(BASE_DIR / "data" / "all_data")
DEFAULT_CLUSTER_DATA_PATH: str = str(BASE_DIR / "data" / "data_cluster")


@dataclass
class ClusteringConfig:
    """Configuration class for clustering parameters and feature mappings."""

    # Paths
    DEFAULT_DATA_PATH: str = str(BASE_DIR / "data" / "all_data")
    data_path: Path = field(default_factory=lambda: Path("./data/"))
    output_path: Path = field(default_factory=lambda: Path("./output/"))
    cluster_data_path: Path = field(
        default_factory=lambda: Path(DEFAULT_CLUSTER_DATA_PATH)
    )

    # Clustering parameters
    k: int = 8
    algorithm: Literal["kmeans", "dbscan", "meanshift"] = "kmeans"

    # DBSCAN parameters
    dbscan_eps: float = 0.3
    dbscan_min_samples: int = 5

    # Mean Shift parameters
    meanshift_bandwidth: Optional[float] = None

    # Preprocessing parameters
    null_handling: Literal["none", "skip", "median"] = "skip"
    outlier_handling: Literal["none", "iqr", "percentile"] = "iqr"
    normalization: Literal["none", "std", "minmax"] = "minmax"
    outlier_percentile: float = 5.0

    # Pipeline options
    years: Optional[List[int]] = None
    writing_mode: bool = False

    # Feature specifications
    # features_spec supports nested lists, e.g. ["RTD_97", ["RTD_91","RTD_72"], ["STD_RTD12"]]
    features_spec: List[Union[str, List[str]]] = field(default_factory=list)


    features_for_all: List[str] = field(
        default_factory=lambda: [
            "STD_RTD146",  # FFO / Nợ vay
            "STD_RTD71",  # Hệ số Nợ vay/Vốn CSH - PTC
            "STD_RTD96",  # Tổng nợ vay thuần/EBITDA
            "STD_RTD97",  # EBITDA/Chi phí lãi vay
            "STD_RTD98",  # CFO/Tổng nợ vay
            "STD_RTD99",  # Lợi nhuận hoạt động/Lãi vay
            "STD_RTD1",  # Tổng tài sản/Vốn chủ sở hữu
            "STD_RTD72",  # Hệ số EBIT/Nợ vay
            "STD_RTD148",  # Tổng nợ vay/EBITDA
            "STD_RTD118",  # Thanh khoản - Dòng tiền
            "STD_RTD92",  # Chỉ số thanh toán ngắn hạn
            "STD_RTD93",  # Chỉ số thanh toán nhanh
            "STD_RTD94",  # Chỉ số thanh toán tức thời
            "STD_RTD95",  # CFO/Nợ ngắn hạn
            "STD_RTD147",  # (FFO + Cash)/Nợ vay ngắn hạn
        ]
    )

    # Features for cluster-specific analysis (tiering)
    features_for_cluster: List[str] = field(
        default_factory=lambda: [
            "STD_RTD74",  # Vòng quay khoản phải thu
            "STD_RTD76",  # Vòng quay vốn lưu động
            "STD_RTD77",  # EBITDA/Tổng Tài sản
            "STD_RTD78",  # Vòng quay tổng tài sản
            "STD_RTD81",  # Chu kỳ tiền mặt
            "STD_RTD64",  # Vòng quay khoản phải trả
            "STD_RTD75",  # Vòng quay hàng tồn kho
            "STD_RTD13",  # Tổng tài sản (TTS)
            "STD_RTD14",  # Vốn chủ sở hữu (Vốn CSH)
            "STD_RTD31",  # Doanh thu hoạt động TTM
            "empl_qtty",  # Số lượng nhân viên
            "STD_RTD26",  # Biên lợi nhuận trước lãi vay, thuế và khấu hao
            "STD_RTD8",  # ROA
            "STD_RTD82",  # Tỷ suất sinh lời trên vốn kinh doanh (ROCE)
            "STD_RTD83",  # Biên lợi nhuận trước lãi vay và thuế
            "STD_RTD84",  # Biên lợi nhuận hoạt động
            "STD_RTD85",  # Biên lợi nhuận gộp
            "STD_RTD86",  # Biên LNST
            "STD_RTD9",  # ROE
            "STD_RTD11",  # Lợi nhuận sau thuế (YoY)
            "STD_RTD28",  # Doanh thu TTM (YoY)
            "STD_RTD87",  # EBIT TTM (YoY)
            "STD_RTD88",  # Tăng trưởng tài sản
            "STD_RTD89",  # Tăng trưởng vốn chủ sở hữu
        ]
    )

    # Feature name mappings (Vietnamese descriptions)
    FEATURE_MAPPING = {
        "STD_RTD146": "FFO / Nợ vay",
        "STD_RTD71": "Hệ số Nợ vay/Vốn CSH - PTC",
        "STD_RTD96": "Tổng nợ vay thuần/EBITDA",
        "STD_RTD97": "EBITDA/Chi phí lãi vay",
        "STD_RTD98": "Lưu chuyển tiền tệ thuần từ các hoạt động sản xuất kinh doanh (CFO)/Tổng nợ vay",
        "STD_RTD99": "Lợi nhuận hoạt động/ Lãi vay",
        "STD_RTD1": "Tổng tài sản/Vốn chủ sở hữu",
        "STD_RTD72": "Hệ số EBIT/Nợ vay",
        "STD_RTD148": "Tổng nợ vay/EBITDA",
        "STD_RTD74": "Vòng quay khoản phải thu",
        "STD_RTD76": "Vòng quay vốn lưu động",
        "STD_RTD77": "EBITDA/Tổng Tài sản",
        "STD_RTD78": "Vòng quay tổng tài sản",
        "STD_RTD81": "Chu kỳ tiền mặt",
        "STD_RTD64": "Vòng quay khoản phải trả",
        "STD_RTD75": "Vòng quay hàng tồn kho",
        "STD_RTD13": "Tổng tài sản (TTS)",
        "STD_RTD14": "Vốn chủ sở hữu (Vốn CSH)",
        "STD_RTD31": "Doanh thu hoạt động TTM",
        "empl_qtty": "Số lượng nhân viên",
        "STD_RTD26": "Biên lợi nhuận trước lãi vay, thuế và khấu hao",
        "STD_RTD8": "ROA",
        "STD_RTD82": "Tỷ suất sinh lời trên vốn kinh doanh (ROCE)",
        "STD_RTD83": "Biên lợi nhuận trước lãi vay và thuế",
        "STD_RTD84": "Biên lợi nhuận hoạt động",
        "STD_RTD85": "Biên lợi nhuận gộp",
        "STD_RTD86": "Biên LNST",
        "STD_RTD9": "ROE",
        "STD_RTD11": "Lợi nhuận sau thuế (YoY)",
        "STD_RTD28": "Doanh thu TTM (YoY)",
        "STD_RTD87": "Lợi nhuận trước thuế và lãi vay (EBIT) TTM (YoY)",
        "STD_RTD88": "Tăng trưởng tài sản",
        "STD_RTD89": "Tăng trưởng vốn chủ sở hữu",
        "STD_RTD118": "Thanh khoản - Dòng tiền",
        "STD_RTD92": "Chỉ số thanh toán ngắn hạn",
        "STD_RTD93": "Chỉ số thanh toán nhanh",
        "STD_RTD94": "Chỉ số thanh toán tức thời",
        "STD_RTD95": "CFO/Nợ ngắn hạn",
        "STD_RTD147": "(FFO + Cash) / Nợ vay ngắn hạn",
    }

    # Good/Bad mapping for tiering (high_good = higher values are better)
    GOOD_BAD_MAPPING = {
        "STD_RTD146": "high_good",  # FFO / Nợ vay (cao hơn → tốt hơn)
        "STD_RTD71": "low_good",  # Hệ số Nợ vay/Vốn CSH - PTC (thấp hơn → tốt hơn)
        "STD_RTD96": "low_good",  # Tổng nợ vay thuần/EBITDA (thấp hơn → tốt hơn)
        "STD_RTD97": "high_good",  # EBITDA/Chi phí lãi vay (cao hơn → tốt hơn)
        "STD_RTD98": "high_good",  # CFO/Nợ vay (cao hơn → tốt hơn)
        "STD_RTD99": "high_good",  # Lợi nhuận hoạt động/Lãi vay (cao hơn → tốt hơn)
        "STD_RTD1": "low_good",  # Tổng tài sản/Vốn chủ sở hữu (thấp hơn → tốt hơn)
        "STD_RTD72": "high_good",  # EBIT/Nợ vay (cao hơn → tốt hơn)
        "STD_RTD148": "low_good",  # Tổng nợ vay/EBITDA (thấp hơn → tốt hơn)
        "STD_RTD74": "high_good",  # Vòng quay khoản phải thu (cao hơn → tốt hơn)
        "STD_RTD76": "high_good",  # Vòng quay vốn lưu động (cao hơn → tốt hơn)
        "STD_RTD77": "high_good",  # EBITDA/Tổng tài sản (cao hơn → tốt hơn)
        "STD_RTD78": "high_good",  # Vòng quay tổng tài sản (cao hơn → tốt hơn)
        "STD_RTD81": "low_good",  # Chu kỳ tiền mặt (thấp hơn → tốt hơn)
        "STD_RTD64": "low_good",  # Vòng quay khoản phải trả (cao hơn → tốt hơn)
        "STD_RTD75": "high_good",  # Vòng quay hàng tồn kho (cao hơn → tốt hơn)
        "STD_RTD26": "high_good",  # Biên lợi nhuận EBITDA (cao hơn → tốt hơn)
        "STD_RTD8": "high_good",  # ROA (cao hơn → tốt hơn)
        "STD_RTD82": "high_good",  # ROCE (cao hơn → tốt hơn)
        "STD_RTD83": "high_good",  # Biên EBIT (cao hơn → tốt hơn)
        "STD_RTD84": "high_good",  # Biên lợi nhuận hoạt động (cao hơn → tốt hơn)
        "STD_RTD85": "high_good",  # Biên lợi nhuận gộp (cao hơn → tốt hơn)
        "STD_RTD86": "high_good",  # Biên LNST (cao hơn → tốt hơn)
        "STD_RTD9": "high_good",  # ROE (cao hơn → tốt hơn)
        "STD_RTD11": "high_good",  # Lợi nhuận sau thuế YoY (cao hơn → tốt hơn)
        "STD_RTD28": "high_good",  # Doanh thu YoY (cao hơn → tốt hơn)
        "STD_RTD87": "high_good",  # EBIT YoY (cao hơn → tốt hơn)
        "STD_RTD88": "high_good",  # Tăng trưởng tài sản (cao hơn → tốt hơn)
        "STD_RTD89": "high_good",  # Tăng trưởng vốn CSH (cao hơn → tốt hơn)
        "STD_RTD92": "high_good",  # Chỉ số thanh toán ngắn hạn (cao hơn → tốt hơn)
        "STD_RTD93": "high_good",  # Chỉ số thanh toán nhanh (cao hơn → tốt hơn)
        "STD_RTD94": "high_good",  # Chỉ số thanh toán tức thời (cao hơn → tốt hơn)
        "STD_RTD95": "high_good",  # CFO/Nợ ngắn hạn (cao hơn → tốt hơn)
        "STD_RTD147": "high_good",  # (FFO + Cash)/Nợ vay ngắn hạn (cao hơn → tốt hơn)
        "STD_RTD118": "high_good",
        "STD_RTD13": "high_good",
        "STD_RTD14": "high_good",
        "STD_RTD31": "high_good",
        "empl_qtty": "high_good",
    }

    # Logging options
    file_logger: bool = False
    log_dir: str = "output"
    log_filename: Optional[str] = None

    def validate(self) -> None:
        """Validate configuration parameters."""
        if self.k <= 0:
            raise ValueError("Number of clusters (k) must be positive")

        if not self.features_for_all and not self.features_for_cluster:
            raise ValueError("At least one feature list must be specified")

        if self.outlier_percentile <= 0 or self.outlier_percentile >= 50:
            raise ValueError("Outlier percentile must be between 0 and 50")


# Global configuration instance
config = ClusteringConfig()
