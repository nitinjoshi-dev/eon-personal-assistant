"""
Health Check Routes

Provides health check endpoint for monitoring API status.
"""

from fastapi import APIRouter, status, HTTPException
from pydantic import BaseModel
from datetime import datetime
from typing import Dict, Optional
from config.settings import settings
from database.connection import check_db_connection
from rag.qdrant_client import get_qdrant_client
from models.litellm_wrapper import get_llm

router = APIRouter()


class HealthResponse(BaseModel):
    """Health check response model"""
    status: str
    environment: str
    version: str
    timestamp: datetime
    components: Optional[Dict[str, str]] = None


@router.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health_check():
    """
    Health check endpoint
    
    Returns basic API status and information.
    Used for monitoring and load balancer health checks.
    """
    return HealthResponse(
        status="healthy",
        environment=settings.app_env,
        version="1.0.0",
        timestamp=datetime.utcnow()
    )


@router.get("/health/detailed", status_code=status.HTTP_200_OK)
async def detailed_health_check():
    """
    Detailed health check with component status
    
    Checks database, Qdrant, and LLM availability.
    """
    components = {}
    overall_healthy = True
    
    # Check database
    try:
        db_healthy = await check_db_connection()
        components["database"] = "healthy" if db_healthy else "unhealthy"
        if not db_healthy:
            overall_healthy = False
    except Exception as e:
        components["database"] = f"error: {str(e)}"
        overall_healthy = False
    
    # Check Qdrant
    try:
        qdrant_client = get_qdrant_client()
        qdrant_healthy = qdrant_client.health_check()
        components["qdrant"] = "healthy" if qdrant_healthy else "unhealthy"
        if not qdrant_healthy:
            overall_healthy = False
    except Exception as e:
        components["qdrant"] = f"error: {str(e)}"
        overall_healthy = False
    
    # Check LLM (basic check)
    try:
        llm = get_llm()
        # Just check if instance exists, actual availability check is expensive
        components["llm"] = "available"
    except Exception as e:
        components["llm"] = f"error: {str(e)}"
        overall_healthy = False
    
    if not overall_healthy:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "unhealthy",
                "components": components
            }
        )
    
    return {
        "status": "healthy",
        "environment": settings.app_env,
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat(),
        "components": components
    }


@router.get("/ready", status_code=status.HTTP_200_OK)
async def readiness_check():
    """
    Readiness check endpoint
    
    Returns 200 if service is ready to accept traffic.
    """
    # Check critical dependencies
    db_ready = await check_db_connection()
    
    if not db_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready: database unavailable"
        )
    
    return {"status": "ready"}

