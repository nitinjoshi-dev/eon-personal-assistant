"""
Chat Request/Response Models

Models for chat endpoint requests and responses.
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    message: str = Field(..., min_length=1, max_length=10000, description="User message")
    model: Optional[str] = Field(None, description="Model to use (e.g., 'ollama/llama2', 'gpt-4')")
    temperature: Optional[float] = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: Optional[int] = Field(None, gt=0, description="Maximum tokens to generate")


class ChatResponse(BaseModel):
    """Response model for chat endpoint"""
    response: str = Field(..., description="LLM response")
    model: str = Field(..., description="Model used")
    trace_id: str = Field(..., description="Request trace ID")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

