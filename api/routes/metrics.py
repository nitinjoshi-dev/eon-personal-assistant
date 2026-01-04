"""
Metrics Routes

Prometheus metrics endpoint.
"""

from fastapi import APIRouter, Response
from core.metrics import get_metrics

router = APIRouter()


@router.get("/metrics")
async def metrics():
    """
    Prometheus metrics endpoint
    
    Returns metrics in Prometheus format.
    """
    metrics_data, content_type = get_metrics()
    return Response(content=metrics_data, media_type=content_type)

