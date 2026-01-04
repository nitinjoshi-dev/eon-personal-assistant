"""
Integration tests for chat flow
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock, MagicMock
import sys
import json

# Mock all heavy dependencies
sys.modules['litellm'] = Mock()
mock_qdrant = Mock()
mock_qdrant.models = Mock()
sys.modules['qdrant_client'] = mock_qdrant
sys.modules['qdrant_client.models'] = mock_qdrant.models
sys.modules['sentence_transformers'] = Mock()
sys.modules['langchain'] = Mock()

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


@pytest.fixture
def mock_all_services():
    """Mock all external services"""
    with patch('api.routes.chat.chat_service') as mock_chat, \
         patch('api.routes.chat.get_db_session') as mock_db:
        
        # Mock database session
        mock_session = MagicMock()
        mock_db.return_value.__aenter__ = AsyncMock(return_value=mock_session)
        mock_db.return_value.__aexit__ = AsyncMock(return_value=None)
        
        # Mock chat service
        mock_chat.process_chat = AsyncMock(return_value={
            "response": "Test response",
            "model": "ollama/llama2",
            "trace_id": "test-trace"
        })
        mock_chat._save_chat_history = AsyncMock()
        
        yield mock_chat, mock_session


def test_chat_sync_endpoint(mock_all_services):
    """Test synchronous chat endpoint"""
    response = client.post(
        "/api/v1/chat/sync",
        json={
            "message": "Hello, how are you?",
            "model": "ollama/llama2"
        }
    )
    
    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert "model" in data
    assert "trace_id" in data


def test_chat_sync_with_default_model(mock_all_services):
    """Test chat with default model"""
    response = client.post(
        "/api/v1/chat/sync",
        json={"message": "Hello"}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert "response" in data


def test_chat_validation(mock_all_services):
    """Test chat request validation"""
    # Empty message
    response = client.post(
        "/api/v1/chat/sync",
        json={"message": ""}
    )
    assert response.status_code == 422
    
    # Missing message
    response = client.post(
        "/api/v1/chat/sync",
        json={}
    )
    assert response.status_code == 422


def test_health_check():
    """Test health check endpoint"""
    response = client.get("/api/v1/health")
    
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "timestamp" in data


def test_metrics_endpoint():
    """Test metrics endpoint"""
    response = client.get("/api/v1/metrics")
    
    assert response.status_code == 200
    # Should return Prometheus format
    assert "text/plain" in response.headers.get("content-type", "")

