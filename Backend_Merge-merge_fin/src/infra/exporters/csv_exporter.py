"""
CSV export utilities.
Handles exporting data to CSV format with proper formatting and encoding.
"""

from __future__ import annotations

import csv
from io import StringIO
from typing import Any, Dict, List, Optional


class CSVExporter:
    """Utility class for exporting data to CSV format."""

    def to_csv_str(
        self, items: List[Dict[str, Any]], fieldnames: List[str], delimiter: str = ","
    ) -> str:
        """
        Convert list of dictionaries to CSV string.

        Args:
            items: List of dictionaries to export
            fieldnames: List of field names (column headers)
            delimiter: CSV delimiter

        Returns:
            CSV string
        """
        if not items:
            return ""

        output = StringIO()
        writer = csv.DictWriter(output, fieldnames=fieldnames, delimiter=delimiter)

        # Write header
        writer.writeheader()

        # Write data rows
        for item in items:
            # Only include fields that are in fieldnames
            row = {field: item.get(field, "") for field in fieldnames}
            writer.writerow(row)

        return output.getvalue()

    def to_csv_file(
        self,
        items: List[Dict[str, Any]],
        file_path: str,
        fieldnames: List[str],
        delimiter: str = ",",
    ) -> None:
        """
        Export list of dictionaries to CSV file.

        Args:
            items: List of dictionaries to export
            file_path: Path to output CSV file
            fieldnames: List of field names (column headers)
            delimiter: CSV delimiter
        """
        csv_content = self.to_csv_str(items, fieldnames, delimiter)

        with open(file_path, "w", encoding="utf-8", newline="") as f:
            f.write(csv_content)

    def export_clustering_results(
        self, items: List[Dict[str, Any]], feature_name: str
    ) -> str:
        """
        Export clustering results with standard field names.

        Args:
            items: List of clustering result dictionaries
            feature_name: Name of the feature that was clustered

        Returns:
            CSV string
        """
        fieldnames = [
            "taxcode",
            "sector_unique_id",
            feature_name,
            f"{feature_name}_normalized",
            "cluster_label",
        ]

        return self.to_csv_str(items, fieldnames)

    def export_tiering_results(
        self, items: List[Dict[str, Any]], indicator: str
    ) -> str:
        """
        Export tiering results with standard field names.

        Args:
            items: List of tiering result dictionaries
            indicator: Name of the indicator that was tiered

        Returns:
            CSV string
        """
        fieldnames = ["taxcode", "sector", "cluster_label", indicator]

        return self.to_csv_str(items, fieldnames)
