"""
Unit tests for document repository
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID
from database.repositories.document_repository import DocumentRepository
from database.models import Document


@pytest.mark.asyncio
async def test_get_by_content_hash():
    """Test getting document by content hash"""
    repo = DocumentRepository()
    
    db = MagicMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    db.execute = AsyncMock(return_value=mock_result)
    
    result = await repo.get_by_content_hash(db, "test-hash")
    
    assert result is None
    db.execute.assert_called_once()


@pytest.mark.asyncio
async def test_get_by_id():
    """Test getting document by ID"""
    repo = DocumentRepository()
    
    db = MagicMock()
    mock_result = MagicMock()
    doc = Document(
        id=UUID('12345678-1234-1234-1234-123456789012'),
        filename="test.md",
        file_type="markdown",
        file_size=100,
        content_hash="hash"
    )
    mock_result.scalar_one_or_none.return_value = doc
    db.execute = AsyncMock(return_value=mock_result)
    
    result = await repo.get_by_id(db, UUID('12345678-1234-1234-1234-123456789012'))
    
    assert result is not None
    assert result.filename == "test.md"


@pytest.mark.asyncio
async def test_list_all():
    """Test listing all documents"""
    repo = DocumentRepository()
    
    db = MagicMock()
    mock_result = MagicMock()
    docs = [
        Document(
            id=UUID('12345678-1234-1234-1234-123456789012'),
            filename="test1.md",
            file_type="markdown",
            file_size=100,
            content_hash="hash1"
        ),
        Document(
            id=UUID('12345678-1234-1234-1234-123456789013'),
            filename="test2.md",
            file_type="markdown",
            file_size=200,
            content_hash="hash2"
        )
    ]
    mock_result.scalars.return_value.all.return_value = docs
    db.execute = AsyncMock(return_value=mock_result)
    
    result = await repo.list_all(db, limit=10)
    
    assert len(result) == 2
    assert result[0].filename == "test1.md"


@pytest.mark.asyncio
async def test_delete():
    """Test deleting document"""
    repo = DocumentRepository()
    
    db = MagicMock()
    doc = Document(
        id=UUID('12345678-1234-1234-1234-123456789012'),
        filename="test.md",
        file_type="markdown",
        file_size=100,
        content_hash="hash"
    )
    repo.get_by_id = AsyncMock(return_value=doc)
    db.delete = AsyncMock()
    db.flush = AsyncMock()
    
    result = await repo.delete(db, UUID('12345678-1234-1234-1234-123456789012'))
    
    assert result is True
    db.delete.assert_called_once()
    db.flush.assert_called_once()


@pytest.mark.asyncio
async def test_delete_not_found():
    """Test deleting non-existent document"""
    repo = DocumentRepository()
    
    db = MagicMock()
    repo.get_by_id = AsyncMock(return_value=None)
    
    result = await repo.delete(db, UUID('12345678-1234-1234-1234-123456789012'))
    
    assert result is False

