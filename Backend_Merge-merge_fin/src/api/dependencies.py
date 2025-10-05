"""
API dependencies and middleware.
Provides dependency injection and shared resources for API endpoints.
"""

from __future__ import annotations

import time
from functools import wraps
from typing import Optional

from flask import g, jsonify, request

from ..utils.logger import get_logger

logger = get_logger(__name__)


class APIMiddleware:
    """Middleware for API requests."""

    @staticmethod
    def log_request():
        """Log incoming requests."""

        def decorator(f):
            @wraps(f)
            def decorated_function(*args, **kwargs):
                start_time = time.time()

                # Log request info
                logger.info(
                    f"API Request: {request.method} {request.path} "
                    f"from {request.remote_addr}"
                )

                try:
                    # Execute the function
                    result = f(*args, **kwargs)

                    # Log successful response
                    duration = time.time() - start_time
                    logger.info(
                        f"API Response: {request.path} completed in {duration:.3f}s"
                    )

                    return result

                except Exception as e:
                    # Log error
                    duration = time.time() - start_time
                    logger.error(
                        f"API Error: {request.path} failed in {duration:.3f}s - {str(e)}"
                    )
                    raise

            return decorated_function

        return decorator

    @staticmethod
    def validate_content_type(required_type: str = "application/json"):
        """Validate request content type."""

        def decorator(f):
            @wraps(f)
            def decorated_function(*args, **kwargs):
                if request.method in ["POST", "PUT", "PATCH"]:
                    content_type = request.content_type
                    if content_type and not content_type.startswith(required_type):
                        return (
                            jsonify(
                                {
                                    "error": f"Content-Type must be {required_type}",
                                    "received": content_type,
                                }
                            ),
                            400,
                        )

                return f(*args, **kwargs)

            return decorated_function

        return decorator

    @staticmethod
    def handle_errors():
        """Handle and format errors consistently."""

        def decorator(f):
            @wraps(f)
            def decorated_function(*args, **kwargs):
                try:
                    return f(*args, **kwargs)
                except ValueError as e:
                    logger.warning(f"Validation error: {str(e)}")
                    return jsonify({"error": "Validation error", "detail": str(e)}), 400
                except FileNotFoundError as e:
                    logger.error(f"File not found: {str(e)}")
                    return jsonify({"error": "File not found", "detail": str(e)}), 404
                except PermissionError as e:
                    logger.error(f"Permission error: {str(e)}")
                    return (
                        jsonify({"error": "Permission denied", "detail": str(e)}),
                        403,
                    )
                except Exception as e:
                    logger.error(f"Unexpected error: {str(e)}")
                    return (
                        jsonify({"error": "Internal server error", "detail": str(e)}),
                        500,
                    )

            return decorated_function

        return decorator


class RequestContext:
    """Context for storing request-specific data."""

    def __init__(self):
        self.start_time: Optional[float] = None
        self.user_id: Optional[str] = None
        self.request_id: Optional[str] = None

    def set_start_time(self):
        """Set request start time."""
        self.start_time = time.time()

    def get_duration(self) -> float:
        """Get request duration in seconds."""
        if self.start_time is None:
            return 0.0
        return time.time() - self.start_time


def get_request_context() -> RequestContext:
    """Get or create request context."""
    if not hasattr(g, "request_context"):
        g.request_context = RequestContext()
        g.request_context.set_start_time()

    return g.request_context


def validate_json_request(required_fields: Optional[list] = None):
    """Validate JSON request and check required fields."""

    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            # Check if request has JSON
            if not request.is_json:
                return (
                    jsonify(
                        {
                            "error": "Request must be JSON",
                            "detail": "Content-Type must be application/json",
                        }
                    ),
                    400,
                )

            # Get JSON data
            try:
                data = request.get_json()
                if data is None:
                    return (
                        jsonify(
                            {
                                "error": "Invalid JSON",
                                "detail": "Request body must contain valid JSON",
                            }
                        ),
                        400,
                    )
            except Exception as e:
                return jsonify({"error": "JSON parse error", "detail": str(e)}), 400

            # Check required fields
            if required_fields:
                missing_fields = []
                for field in required_fields:
                    if field not in data or data[field] is None:
                        missing_fields.append(field)

                if missing_fields:
                    return (
                        jsonify(
                            {
                                "error": "Missing required fields",
                                "detail": f"Required fields: {', '.join(missing_fields)}",
                            }
                        ),
                        400,
                    )

            return f(*args, **kwargs)

        return decorated_function

    return decorator


def rate_limit(max_requests: int = 100, window_seconds: int = 60):
    """Simple rate limiting decorator."""
    request_counts = {}

    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            # Get client IP
            client_ip = request.remote_addr or "unknown"
            current_time = time.time()

            # Clean old entries
            cutoff_time = current_time - window_seconds
            request_counts[client_ip] = [
                timestamp
                for timestamp in request_counts.get(client_ip, [])
                if timestamp > cutoff_time
            ]

            # Check rate limit
            if len(request_counts.get(client_ip, [])) >= max_requests:
                return (
                    jsonify(
                        {
                            "error": "Rate limit exceeded",
                            "detail": f"Maximum {max_requests} requests per {window_seconds} seconds",
                        }
                    ),
                    429,
                )

            # Add current request
            if client_ip not in request_counts:
                request_counts[client_ip] = []
            request_counts[client_ip].append(current_time)

            return f(*args, **kwargs)

        return decorated_function

    return decorator


# Global dependencies
api_middleware = APIMiddleware()
