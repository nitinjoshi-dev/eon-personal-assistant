"""
Unit tests for knowledge service
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock, MagicMock
import sys
from uuid import UUID

# Mock dependencies
sys.modules['litellm'] = Mock()
mock_qdrant = Mock()
mock_qdrant.models = Mock()
sys.modules['qdrant_client'] = mock_qdrant
sys.modules['qdrant_client.models'] = mock_qdrant.models

from services.knowledge_service import KnowledgeService
from database.models import Document


@pytest.fixture
def mock_ingestion_service():
    """Mock IngestionService"""
    with patch('services.knowledge_service.IngestionService') as mock:
        service_instance = MagicMock()
        service_instance.ingest_document = AsyncMock(return_value={
            "document_id": "test-doc-id",
            "filename": "test.md",
            "chunks": 5,
            "version": 1
        })
        mock.return_value = service_instance
        yield service_instance


@pytest.fixture
def mock_document_repo():
    """Mock DocumentRepository"""
    with patch('services.knowledge_service.DocumentRepository') as mock:
        repo_instance = MagicMock()
        repo_instance.list_all = AsyncMock(return_value=[])
        repo_instance.delete = AsyncMock(return_value=True)
        repo_instance.get_by_id = AsyncMock(return_value=None)
        mock.return_value = repo_instance
        yield repo_instance


@pytest.fixture
def mock_vector_store():
    """Mock VectorStore"""
    with patch('services.knowledge_service.VectorStore') as mock:
        store_instance = MagicMock()
        store_instance.delete_document.return_value = True
        mock.return_value = store_instance
        yield store_instance


@pytest.mark.asyncio
async def test_ingest_document(mock_ingestion_service, mock_document_repo, mock_vector_store):
    """Test document ingestion"""
    service = KnowledgeService()
    
    db = MagicMock()
    result = await service.ingest_document(
        db=db,
        filename="test.md",
        content="# Test\nContent here"
    )
    
    assert "document_id" in result
    assert result["filename"] == "test.md"
    assert result["chunks"] == 5


@pytest.mark.asyncio
async def test_list_documents(mock_ingestion_service, mock_document_repo, mock_vector_store):
    """Test listing documents"""
    from datetime import datetime
    
    # Mock document with timestamps
    doc = Document(
        id=UUID('12345678-1234-1234-1234-123456789012'),
        filename="test.md",
        file_type="markdown",
        file_size=100,
        content_hash="hash123",
        current_version=1,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow()
    )
    mock_document_repo.list_all = AsyncMock(return_value=[doc])
    
    service = KnowledgeService()
    service.document_repo = mock_document_repo
    
    db = MagicMock()
    result = await service.list_documents(db, limit=10)
    
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["filename"] == "test.md"


@pytest.mark.asyncio
async def test_delete_document(mock_ingestion_service, mock_document_repo, mock_vector_store):
    """Test deleting document"""
    from uuid import UUID
    
    service = KnowledgeService()
    service.vector_store = mock_vector_store
    service.document_repo = mock_document_repo
    
    # Mock successful delete
    mock_document_repo.delete = AsyncMock(return_value=True)
    mock_vector_store.delete_document.return_value = True
    
    db = MagicMock()
    result = await service.delete_document(db, "12345678-1234-1234-1234-123456789012")
    
    assert result is True
    mock_vector_store.delete_document.assert_called_once()
    mock_document_repo.delete.assert_called_once()


@pytest.mark.asyncio
async def test_get_document(mock_ingestion_service, mock_document_repo, mock_vector_store):
    """Test getting document"""
    from datetime import datetime
    
    doc = Document(
        id=UUID('12345678-1234-1234-1234-123456789012'),
        filename="test.md",
        file_type="markdown",
        file_size=100,
        content_hash="hash123",
        current_version=1,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow()
    )
    mock_document_repo.get_by_id = AsyncMock(return_value=doc)
    
    service = KnowledgeService()
    service.document_repo = mock_document_repo
    
    db = MagicMock()
    result = await service.get_document(db, "12345678-1234-1234-1234-123456789012")
    
    assert result is not None
    assert result["filename"] == "test.md"

