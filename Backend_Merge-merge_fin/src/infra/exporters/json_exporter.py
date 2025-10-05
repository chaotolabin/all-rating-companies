"""
JSON export utilities.
Handles exporting data to JSON format with proper serialization.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List


class JSONExporter:
    """Utility class for exporting data to JSON format."""

    def to_json_str(self, data: Any, indent: int = 2) -> str:
        """
        Convert data to JSON string.

        Args:
            data: Data to serialize
            indent: JSON indentation level

        Returns:
            JSON string
        """
        return json.dumps(
            data, indent=indent, ensure_ascii=False, default=self._json_serializer
        )

    def to_json_file(self, data: Any, file_path: str, indent: int = 2) -> None:
        """
        Export data to JSON file.

        Args:
            data: Data to serialize
            file_path: Path to output JSON file
            indent: JSON indentation level
        """
        json_content = self.to_json_str(data, indent)

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(json_content)

    def export_clustering_response(self, response_data: Dict[str, Any]) -> str:
        """
        Export clustering response with proper formatting.

        Args:
            response_data: Clustering response data

        Returns:
            JSON string
        """
        return self.to_json_str(response_data)

    def export_tiering_response(self, response_data: Dict[str, Any]) -> str:
        """
        Export tiering response with proper formatting.

        Args:
            response_data: Tiering response data

        Returns:
            JSON string
        """
        return self.to_json_str(response_data)

    def _json_serializer(self, obj: Any) -> Any:
        """
        Custom JSON serializer for special types.

        Args:
            obj: Object to serialize

        Returns:
            JSON-serializable representation
        """
        if isinstance(obj, datetime):
            return obj.isoformat()
        elif hasattr(obj, "tolist"):  # numpy arrays
            return obj.tolist()
        elif hasattr(obj, "__dict__"):  # custom objects
            return obj.__dict__
        else:
            return str(obj)
