"""
Unit tests for chat service
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock, MagicMock
import sys
from uuid import UUID

# Mock dependencies
sys.modules['litellm'] = Mock()

from services.chat_service import ChatService
from database.models import ChatHistory


@pytest.fixture
def mock_llm():
    """Mock LiteLLM"""
    with patch('services.chat_service.get_llm') as mock:
        llm_instance = MagicMock()
        llm_instance.default_model = "ollama/llama2"
        llm_instance.generate = AsyncMock(return_value="Test response")
        mock.return_value = llm_instance
        yield llm_instance


@pytest.fixture
def mock_chat_repo():
    """Mock ChatRepository"""
    with patch('services.chat_service.ChatRepository') as mock:
        repo_instance = MagicMock()
        repo_instance.create_message = AsyncMock(return_value=ChatHistory(
            trace_id="test",
            role="user",
            content="test"
        ))
        mock.return_value = repo_instance
        yield repo_instance


@pytest.fixture
def mock_trace_id():
    """Mock trace ID"""
    with patch('services.chat_service.get_trace_id', return_value="test-trace-123"):
        yield


@pytest.mark.asyncio
async def test_process_chat(mock_llm, mock_chat_repo, mock_trace_id):
    """Test processing chat message"""
    service = ChatService()
    
    db = MagicMock()
    result = await service.process_chat(
        db=db,
        message="Hello",
        model="ollama/llama2"
    )
    
    assert "response" in result
    assert "model" in result
    assert "trace_id" in result
    assert result["response"] == "Test response"
    assert result["model"] == "ollama/llama2"
    assert result["trace_id"] == "test-trace-123"


@pytest.mark.asyncio
async def test_process_chat_default_model(mock_llm, mock_chat_repo, mock_trace_id):
    """Test processing chat with default model"""
    service = ChatService()
    
    db = MagicMock()
    result = await service.process_chat(
        db=db,
        message="Hello"
    )
    
    assert result["model"] == service.llm.default_model


@pytest.mark.asyncio
async def test_save_chat_history(mock_llm, mock_chat_repo, mock_trace_id):
    """Test saving chat history"""
    service = ChatService()
    
    db = MagicMock()
    await service._save_chat_history(
        db=db,
        trace_id="test-trace",
        user_message="Hello",
        assistant_response="Hi there",
        model="ollama/llama2"
    )
    
    # Should create two messages (user + assistant)
    assert mock_chat_repo.create_message.call_count == 2

