"""
Logging utilities for the unified backend service.
Provides centralized logging configuration and utilities.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional
from pathlib import Path
from datetime import datetime


def get_logger(name: str, level: int = logging.INFO, file_logger: bool = False, log_dir: str = "output", filename: Optional[str] = None) -> logging.Logger:
    """
    Get a configured logger instance.

    Args:
        name: Logger name (usually __name__)
        level: Logging level
        file_logger: If True, write logs to a file; else log to console
        log_dir: Directory to place log files when file_logger is True
        filename: Optional fixed filename; default uses timestamped filename

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)

    # Avoid adding multiple handlers
    if logger.handlers:
        return logger

    logger.setLevel(level)

    if file_logger:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = Path(log_dir) / (filename or f"tiering_{ts}.log")
        handler: logging.Handler = logging.FileHandler(log_file, encoding="utf-8")
        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(funcName)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(funcName)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    handler.setLevel(level)
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    logger.propagate = False

    return logger


def setup_logging(level: int = logging.INFO, file_logger: bool = False, log_dir: str = "output", filename: Optional[str] = None) -> None:
    """
    Setup global logging configuration.

    Args:
        level: Global logging level
        file_logger: If True, write logs to a file; else console
        log_dir: Directory to place log files
        filename: Optional fixed filename; default uses timestamped filename
    """
    handlers: list[logging.Handler] = []
    if file_logger:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = Path(log_dir) / (filename or f"tiering_{ts}.log")
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(level)
        handlers.append(fh)
    else:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        handlers.append(ch)

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(funcName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
