"""
Trace ID Middleware

Generates and propagates trace IDs for request tracking.
"""

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp
import uuid
import structlog
from contextvars import ContextVar

# Context variable for trace ID
trace_id_var: ContextVar[str] = ContextVar("trace_id", default="")


class TraceIDMiddleware(BaseHTTPMiddleware):
    """
    Middleware to generate and propagate trace IDs
    
    Generates a unique trace ID for each request and:
    - Adds it to request context
    - Includes it in response headers
    - Binds it to logger context for structured logging
    """
    
    def __init__(self, app: ASGIApp):
        super().__init__(app)
        self.logger = structlog.get_logger(__name__)
    
    async def dispatch(self, request: Request, call_next):
        # Generate or extract trace ID from header
        trace_id = request.headers.get("X-Trace-ID", str(uuid.uuid4()))
        
        # Set trace ID in context variable
        trace_id_var.set(trace_id)
        
        # Bind trace ID to logger context
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            trace_id=trace_id,
            method=request.method,
            path=request.url.path,
        )
        
        # Log incoming request
        self.logger.info(
            "Request received",
            method=request.method,
            path=request.url.path,
            client_ip=request.client.host if request.client else None,
        )
        
        try:
            # Process request
            response: Response = await call_next(request)
            
            # Add trace ID to response headers
            response.headers["X-Trace-ID"] = trace_id
            
            # Log response
            self.logger.info(
                "Request completed",
                status_code=response.status_code,
            )
            
            return response
            
        except Exception as e:
            self.logger.error(
                "Request failed",
                error=str(e),
                exc_info=True
            )
            raise


def get_trace_id() -> str:
    """
    Get current trace ID from context
    
    Returns:
        Current trace ID or empty string if not set
    """
    return trace_id_var.get()

