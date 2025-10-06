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
    # Allow overriding port and debug mode via environment variables.
    port = int(os.getenv("PORT", "7001"))
    debug_flag = os.getenv("FLASK_DEBUG", "1") in ("1", "true", "True", "TRUE")
    try:
        app.run(host="0.0.0.0", port=port, debug=debug_flag)
    except OSError as e:
        # Provide a clearer message when the port is already in use.
        print(f"Failed to start server on port {port}: {e}")
        raise


if __name__ == "__main__":
    main()
