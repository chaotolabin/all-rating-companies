"""
File storage utilities.
Handles temporary file storage and management.
"""

from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Optional


class FileStorage:
    """Utility class for managing temporary file storage."""

    def __init__(self, base_path: Optional[Path] = None):
        """
        Initialize file storage.

        Args:
            base_path: Base path for temporary files (defaults to system temp)
        """
        if base_path is None:
            self.base_path = Path(tempfile.gettempdir()) / "unified_backend"
        else:
            self.base_path = Path(base_path)

        # Ensure base directory exists
        self.base_path.mkdir(parents=True, exist_ok=True)

    def save_temp(self, filename: str, content: bytes) -> str:
        """
        Save content to a temporary file.

        Args:
            filename: Original filename (used for extension)
            content: File content as bytes

        Returns:
            Path to the temporary file
        """
        # Generate unique filename
        file_id = uuid.uuid4().hex
        safe_filename = Path(filename).name
        temp_filename = f"{file_id}_{safe_filename}"
        temp_path = self.base_path / temp_filename

        # Write content
        temp_path.write_bytes(content)

        return str(temp_path)

    def save_temp_text(
        self, filename: str, content: str, encoding: str = "utf-8"
    ) -> str:
        """
        Save text content to a temporary file.

        Args:
            filename: Original filename
            content: Text content
            encoding: Text encoding

        Returns:
            Path to the temporary file
        """
        return self.save_temp(filename, content.encode(encoding))

    def cleanup_temp(self, file_path: str | Path) -> bool:
        """
        Clean up a temporary file.

        Args:
            file_path: Path to the temporary file

        Returns:
            True if file was deleted, False otherwise
        """
        try:
            Path(file_path).unlink(missing_ok=True)
            return True
        except Exception:
            return False

    def cleanup_all_temp(self) -> int:
        """
        Clean up all temporary files in the base directory.

        Returns:
            Number of files deleted
        """
        deleted_count = 0

        try:
            for file_path in self.base_path.glob("*"):
                if file_path.is_file():
                    file_path.unlink()
                    deleted_count += 1
        except Exception:
            pass

        return deleted_count

    def get_temp_size(self) -> int:
        """
        Get total size of temporary files in bytes.

        Returns:
            Total size in bytes
        """
        total_size = 0

        try:
            for file_path in self.base_path.glob("*"):
                if file_path.is_file():
                    total_size += file_path.stat().st_size
        except Exception:
            pass

        return total_size
