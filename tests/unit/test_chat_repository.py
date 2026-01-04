"""
Unit tests for chat repository
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from database.repositories.chat_repository import ChatRepository
from database.models import ChatHistory
from uuid import uuid4


@pytest.mark.asyncio
async def test_create_message():
    """Test creating chat message"""
    repo = ChatRepository()
    
    db = MagicMock()
    db.add = MagicMock()
    db.flush = AsyncMock()  # Changed from commit to flush
    db.refresh = AsyncMock()
    
    message = await repo.create_message(
        db=db,
        trace_id="test-trace",
        role="user",
        content="Hello"
    )
    
    assert message is not None
    db.add.assert_called_once()
    db.flush.assert_called_once()  # Changed from commit to flush
    db.refresh.assert_called_once()


@pytest.mark.asyncio
async def test_get_history():
    """Test getting chat history"""
    repo = ChatRepository()
    
    db = MagicMock()
    mock_result = MagicMock()
    messages = [
        ChatHistory(
            trace_id="test-trace",
            role="user",
            content="Hello"
        ),
        ChatHistory(
            trace_id="test-trace",
            role="assistant",
            content="Hi there"
        )
    ]
    mock_result.scalars.return_value.all.return_value = messages
    db.execute = AsyncMock(return_value=mock_result)
    
    result = await repo.get_history(db, trace_id="test-trace", limit=10)
    
    assert len(result) == 2
    assert result[0].role == "user"
    assert result[1].role == "assistant"


@pytest.mark.asyncio
async def test_get_history_no_trace_id():
    """Test getting chat history without trace ID filter"""
    repo = ChatRepository()
    
    db = MagicMock()
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = []
    db.execute = AsyncMock(return_value=mock_result)
    
    result = await repo.get_history(db, limit=10)
    
    assert isinstance(result, list)
    db.execute.assert_called_once()

