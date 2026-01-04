"""
Unit tests for vector store
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
import uuid

# Mock dependencies
mock_qdrant = Mock()
mock_qdrant.models = Mock()
sys.modules['qdrant_client'] = mock_qdrant
sys.modules['qdrant_client.models'] = mock_qdrant.models

from rag.vector_store import VectorStore


@pytest.fixture
def mock_qdrant_client():
    """Mock QdrantClientWrapper"""
    with patch('rag.vector_store.get_qdrant_client') as mock:
        client_wrapper = MagicMock()
        client_wrapper.collection_name = "documents"
        client_wrapper.client = MagicMock()
        mock.return_value = client_wrapper
        yield client_wrapper


@pytest.fixture
def mock_embedding_service():
    """Mock EmbeddingService"""
    with patch('rag.vector_store.get_embedding_service') as mock:
        service = MagicMock()
        service.generate_embedding.return_value = [0.1] * 384
        mock.return_value = service
        yield service


def test_vector_store_init(mock_qdrant_client, mock_embedding_service):
    """Test vector store initialization"""
    store = VectorStore()
    assert store.qdrant_client is not None
    assert store.embedding_service is not None
    assert store.collection_name == "documents"


def test_store_document(mock_qdrant_client, mock_embedding_service):
    """Test storing document chunks"""
    store = VectorStore()
    
    document_id = str(uuid.uuid4())
    chunks = [
        {
            "content": "Chunk 1",
            "chunk_index": 0,
            "filename": "test.md",
            "chunk_hash": "hash1",
            "chunk_length": 7
        },
        {
            "content": "Chunk 2",
            "chunk_index": 1,
            "filename": "test.md",
            "chunk_hash": "hash2",
            "chunk_length": 7
        }
    ]
    
    points_stored = store.store_document(document_id, chunks)
    
    assert points_stored == 2
    assert mock_embedding_service.generate_embedding.call_count == 2
    mock_qdrant_client.client.upsert.assert_called_once()


def test_search_similar(mock_qdrant_client, mock_embedding_service):
    """Test similarity search"""
    store = VectorStore()
    
    # Mock search results
    mock_result1 = MagicMock()
    mock_result1.score = 0.95
    mock_result1.payload = {
        "content": "Result 1",
        "document_id": "doc1",
        "chunk_index": 0,
        "filename": "test.md",
        "chunk_hash": "hash1",
        "chunk_length": 8
    }
    
    mock_result2 = MagicMock()
    mock_result2.score = 0.85
    mock_result2.payload = {
        "content": "Result 2",
        "document_id": "doc1",
        "chunk_index": 1,
        "filename": "test.md",
        "chunk_hash": "hash2",
        "chunk_length": 8
    }
    
    mock_qdrant_client.client.search.return_value = [mock_result1, mock_result2]
    
    results = store.search_similar("test query", top_k=2)
    
    assert len(results) == 2
    assert results[0]["content"] == "Result 1"
    assert results[0]["score"] == 0.95
    assert results[1]["score"] == 0.85
    mock_embedding_service.generate_embedding.assert_called_once_with("test query")


def test_delete_document(mock_qdrant_client, mock_embedding_service):
    """Test deleting document"""
    store = VectorStore()
    
    document_id = "test-doc-id"
    result = store.delete_document(document_id)
    
    assert result is True
    mock_qdrant_client.client.delete.assert_called_once()


def test_get_document_chunks(mock_qdrant_client, mock_embedding_service):
    """Test getting all chunks for a document"""
    store = VectorStore()
    
    # Mock scroll results
    mock_point = MagicMock()
    mock_point.payload = {
        "content": "Chunk content",
        "chunk_index": 0,
        "filename": "test.md"
    }
    
    mock_qdrant_client.client.scroll.return_value = ([mock_point], None)
    
    chunks = store.get_document_chunks("test-doc-id")
    
    assert len(chunks) == 1
    assert chunks[0]["content"] == "Chunk content"

