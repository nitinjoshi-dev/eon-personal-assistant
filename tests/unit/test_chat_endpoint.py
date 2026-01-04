"""
Unit tests for chat endpoint
"""

import pytest
import sys
from unittest.mock import AsyncMock, MagicMock, patch, Mock
from fastapi.testclient import TestClient
from database.models import ChatHistory

# Mock litellm before importing app to avoid SSL issues
sys.modules['litellm'] = Mock()

from api.main import app

client = TestClient(app)


@pytest.mark.asyncio
async def test_chat_sync_endpoint_mocked():
    """Test chat sync endpoint with mocked LLM"""
    messages = [{"role": "user", "content": "Hello"}]
    
    # Mock the LLM response
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content="Hello! How can I help you?"))]
    
    with patch('models.litellm_wrapper.litellm.acompletion', new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = mock_response
        
        # Mock database operations
        with patch('database.repositories.chat_repository.ChatRepository.create_message', new_callable=AsyncMock) as mock_create:
            mock_create.return_value = ChatHistory(
                trace_id="test-trace",
                role="user",
                content="Hello"
            )
            
            response = client.post(
                "/api/v1/chat/sync",
                json={
                    "message": "Hello",
                    "model": "ollama/llama2"
                }
            )
            
            assert response.status_code == 200
            data = response.json()
            assert "response" in data
            assert "model" in data
            assert "trace_id" in data
            assert "timestamp" in data
            assert data["response"] == "Hello! How can I help you?"


def test_chat_sync_validation_error():
    """Test chat endpoint with invalid request"""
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


def test_chat_sync_trace_id_in_response():
    """Test that trace ID is included in response"""
    with patch('models.litellm_wrapper.litellm.acompletion', new_callable=AsyncMock) as mock_llm:
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Response"))]
        mock_llm.return_value = mock_response
        
        with patch('database.repositories.chat_repository.ChatRepository.create_message', new_callable=AsyncMock):
            response = client.post(
                "/api/v1/chat/sync",
                json={"message": "Test"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert "trace_id" in data
            # Trace ID should also be in headers
            assert "X-Trace-ID" in response.headers
            # Response trace_id should match header
            assert data["trace_id"] == response.headers["X-Trace-ID"]

