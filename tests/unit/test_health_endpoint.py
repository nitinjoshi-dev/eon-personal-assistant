"""
Unit tests for health check endpoint
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health_check():
    """Test health check endpoint returns 200 OK"""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data
    assert "version" in data
    assert "environment" in data


def test_health_check_response_model():
    """Test health check response matches model"""
    response = client.get("/api/v1/health")
    data = response.json()
    assert isinstance(data["status"], str)
    assert isinstance(data["environment"], str)
    assert isinstance(data["version"], str)
    assert isinstance(data["timestamp"], str)  # JSON serializes datetime to string


def test_health_check_status_value():
    """Test health check status is 'healthy'"""
    response = client.get("/api/v1/health")
    data = response.json()
    assert data["status"] == "healthy"


def test_health_check_version():
    """Test health check version is correct"""
    response = client.get("/api/v1/health")
    data = response.json()
    assert data["version"] == "1.0.0"

