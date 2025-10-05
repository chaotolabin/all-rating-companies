"""
Simple I/O utilities for CSV file operations.
Handles errors gracefully without crashing the program.
"""

import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
import pandas as pd


def read_csv(file_path: str, **kwargs) -> Optional[pd.DataFrame]:
    """
    Read CSV file with error handling.
    
    Args:
        file_path: Path to CSV file
        **kwargs: Additional arguments for pd.read_csv()
    
    Returns:
        DataFrame if successful, None if error
    """
    try:
        path = Path(file_path)
        if not path.exists():
            logging.getLogger(__name__).warning(f"File not found: {file_path}")
            return None
        
        # Read without forcing index to avoid losing important columns like 'taxcode'
        # Remove accidental index columns if present (e.g., 'Unnamed: 0')
        if 'index_col' in kwargs:
            df = pd.read_csv(file_path, **kwargs)
        else:
            df = pd.read_csv(file_path, index_col=None, **kwargs)
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"]) 
        logging.getLogger(__name__).info(f"✅ Read CSV: {len(df)} rows, {len(df.columns)} columns from {path.name}")
        return df
        
    except Exception as e:
        logging.getLogger(__name__).error(f"❌ Failed to read CSV {file_path}: {e}")
        return None


def write_csv(df: pd.DataFrame, file_path: str, **kwargs) -> bool:
    """
    Write DataFrame to CSV file with error handling.
    
    Args:
        df: DataFrame to write
        file_path: Path to output CSV file
        **kwargs: Additional arguments for df.to_csv()
    
    Returns:
        True if successful, False if error
    """
    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(file_path, **kwargs)
        logging.getLogger(__name__).info(f"✅ Write CSV: {len(df)} rows, {len(df.columns)} columns to {path.name}")
        return True
        
    except Exception as e:
        logging.getLogger(__name__).error(f"❌ Failed to write CSV {file_path}: {e}")
        return False


def read_sector_data(sector: str, data_dir: str = "data/all_data") -> Optional[pd.DataFrame]:
    """
    Read sector data from data directory.
    
    Args:
        sector: Sector code (A-U)
        data_dir: Data directory path
    
    Returns:
        DataFrame if successful, None if error
    """
    if not sector or len(sector) != 1 or not sector.isupper():
        logging.getLogger(__name__).error(f"Invalid sector code: {sector}")
        return None
    
    # Try relative path first
    file_path = Path(data_dir) / f"{sector}.csv"
    if not file_path.exists():
        # Try from project root
        project_root = Path(__file__).parent.parent.parent.parent.parent
        file_path = project_root / data_dir / f"{sector}.csv"
    
    # Debug logging
    logging.getLogger(__name__).debug(f"Trying to read sector {sector} from: {file_path}")
    logging.getLogger(__name__).debug(f"File exists: {file_path.exists()}")
    
    # If still not found, try just the sector file in current directory
    if not file_path.exists():
        file_path = Path(f"{sector}.csv")
        logging.getLogger(__name__).debug(f"Trying simple path: {file_path}")
        logging.getLogger(__name__).debug(f"File exists: {file_path.exists()}")
    
    return read_csv(str(file_path))


def read_all_sectors(data_dir: str = "data/all_data") -> Dict[str, pd.DataFrame]:
    """
    Read all sector data files.
    
    Args:
        data_dir: Data directory path
    
    Returns:
        Dictionary mapping sector codes to DataFrames
    """
    sectors_data = {}
    
    for sector_char in "ABCDEFGHIJKLMNOPQRSTU":
        df = read_sector_data(sector_char, data_dir)
        if df is not None:
            sectors_data[sector_char] = df
        else:
            logging.getLogger(__name__).warning(f"No data found for sector {sector_char}")
    
    logging.getLogger(__name__).info(f"📊 Loaded {len(sectors_data)} sectors")
    return sectors_data


def get_available_sectors(data_dir: str = "data/all_data") -> List[str]:
    """
    Get list of available sector files.
    
    Args:
        data_dir: Data directory path
    
    Returns:
        List of available sector codes
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        return []
    
    available = []
    for sector_char in "ABCDEFGHIJKLMNOPQRSTU":
        sector_file = data_path / f"{sector_char}.csv"
        if sector_file.exists():
            available.append(sector_char)
    
    return available


def validate_csv_structure(df: pd.DataFrame, required_cols: List[str]) -> bool:
    """
    Validate CSV structure has required columns.
    
    Args:
        df: DataFrame to validate
        required_cols: List of required column names
    
    Returns:
        True if valid, False otherwise
    """
    if df is None or df.empty:
        logging.getLogger(__name__).error("DataFrame is None or empty")
        return False
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        logging.getLogger(__name__).error(f"Missing required columns: {missing_cols}")
        return False
    
    return True
