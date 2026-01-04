"""
Response Models

Base response models for API endpoints.
"""

from pydantic import BaseModel, Field
from typing import Optional, Any
from datetime import datetime
from uuid import UUID
from api.middleware.trace_id import get_trace_id


class ErrorResponse(BaseModel):
    """Standard error response model"""
    error: str
    detail: Any
    trace_id: Optional[str] = Field(default_factory=get_trace_id)


class BaseResponse(BaseModel):
    """Base response model with common fields"""
    success: bool = True
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    trace_id: str = Field(default_factory=get_trace_id)

