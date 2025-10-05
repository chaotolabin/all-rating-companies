"""
Main entry point for the unified backend service.
Combines clustering and tiering functionality from backend_cluster and backend_tier.
"""

from __future__ import annotations

import os

from flask import Flask
from flask_cors import CORS

from src.api.routes import create_app

# Set OMP_NUM_THREADS=1 to avoid memory leaks with KMeans on Windows
os.environ["OMP_NUM_THREADS"] = "1"


def main():
    """Main function to run the Flask application."""
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=True)


if __name__ == "__main__":
    main()
