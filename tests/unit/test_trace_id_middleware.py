"""
Unit tests for trace ID middleware
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app
import json

client = TestClient(app)


def test_trace_id_generated():
    """Test that trace ID is generated and included in response headers"""
    response = client.get("/api/v1/health")
    assert "X-Trace-ID" in response.headers
    assert len(response.headers["X-Trace-ID"]) > 0
    # UUID format: 8-4-4-4-12 hex characters
    trace_id = response.headers["X-Trace-ID"]
    assert len(trace_id) == 36  # UUID string length
    assert trace_id.count("-") == 4  # UUID has 4 dashes


def test_trace_id_propagated():
    """Test that custom trace ID from header is propagated"""
    custom_trace_id = "custom-trace-123"
    response = client.get(
        "/api/v1/health",
        headers={"X-Trace-ID": custom_trace_id}
    )
    assert response.headers["X-Trace-ID"] == custom_trace_id


def test_trace_id_unique_per_request():
    """Test that each request gets a unique trace ID"""
    response1 = client.get("/api/v1/health")
    response2 = client.get("/api/v1/health")
    
    trace_id1 = response1.headers["X-Trace-ID"]
    trace_id2 = response2.headers["X-Trace-ID"]
    
    # Should be different (very unlikely to be same UUID)
    assert trace_id1 != trace_id2


def test_trace_id_in_response():
    """Test that trace ID is accessible in response context"""
    response = client.get("/api/v1/health")
    trace_id_header = response.headers["X-Trace-ID"]
    assert trace_id_header is not None
    assert len(trace_id_header) > 0

