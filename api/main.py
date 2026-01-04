"""
EON AI Agent - Main API Application

FastAPI application with routing, middleware, and error handling.
"""

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from contextlib import asynccontextmanager

from api.routes import health, chat, knowledge, metrics
from api.middleware.trace_id import TraceIDMiddleware
from core.logging import setup_logging, get_logger
from config.settings import settings

# Set up structured logging
setup_logging(log_level=settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan events for startup and shutdown"""
    logger.info("Starting EON AI Agent API")
    logger.info(f"Environment: {settings.app_env}")
    logger.info(f"Version: 1.0.0")
    
    # Startup logic
    yield
    
    # Shutdown logic
    logger.info("Shutting down EON AI Agent API")


# Create FastAPI app
app = FastAPI(
    title="EON AI Agent API",
    description="Personal AI Agent with RAG and MCP Integration",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Trace ID middleware (must be first to set up context)
app.add_middleware(TraceIDMiddleware)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(chat.router, prefix="/api/v1", tags=["Chat"])
app.include_router(knowledge.router, prefix="/api/v1", tags=["Knowledge"])
app.include_router(metrics.router, prefix="/api/v1", tags=["Metrics"])


# Global exception handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors"""
    logger.warning(
        "Validation error",
        errors=exc.errors(),
        body=str(exc.body) if exc.body else None
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "detail": exc.errors(),
            "body": str(exc.body) if exc.body else None,
        }
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle all uncaught exceptions"""
    logger.error(
        "Unhandled exception",
        error=str(exc),
        exc_info=True
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "detail": str(exc) if settings.debug else "An unexpected error occurred"
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.reload,
        reload_dirs=["api", "agent", "rag", "models", "services", "core", "config", "database"]
    )
