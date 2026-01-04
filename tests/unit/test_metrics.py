"""
Unit tests for metrics
"""

import pytest
from core.metrics import get_metrics, request_duration, request_count, llm_call_duration


def test_get_metrics():
    """Test getting Prometheus metrics"""
    metrics_data, content_type = get_metrics()
    
    assert isinstance(metrics_data, bytes)
    assert "text/plain" in content_type
    assert "charset=utf-8" in content_type
    assert len(metrics_data) > 0


def test_metrics_defined():
    """Test that metrics are defined"""
    assert request_duration is not None
    assert request_count is not None
    assert llm_call_duration is not None


def test_request_duration_histogram():
    """Test request duration histogram"""
    # Just verify it's callable
    request_duration.labels(method="GET", endpoint="/health", status=200).observe(0.1)
    assert True  # If no exception, it works

