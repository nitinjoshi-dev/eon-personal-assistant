"""
Comprehensive unit tests for vector store
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
import uuid

# Mock dependencies
mock_qdrant = Mock()
mock_qdrant.models = Mock()
mock_qdrant.http = Mock()
mock_qdrant.http.models = Mock()
sys.modules['qdrant_client'] = mock_qdrant
sys.modules['qdrant_client.models'] = mock_qdrant.models
sys.modules['qdrant_client.http'] = mock_qdrant.http
sys.modules['qdrant_client.http.models'] = mock_qdrant.http.models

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


def test_store_document_single_chunk(mock_qdrant_client, mock_embedding_service):
    """Test storing document with single chunk"""
    store = VectorStore()
    
    document_id = str(uuid.uuid4())
    chunks = [{
        "content": "Single chunk",
        "chunk_index": 0,
        "filename": "test.md",
        "chunk_hash": "hash1",
        "chunk_length": 12
    }]
    
    points_stored = store.store_document(document_id, chunks)
    
    assert points_stored == 1
    mock_embedding_service.generate_embedding.assert_called_once_with("Single chunk")
    mock_qdrant_client.client.upsert.assert_called_once()


def test_search_similar_with_document_id_filter(mock_qdrant_client, mock_embedding_service):
    """Test search with document ID filter"""
    store = VectorStore()
    
    # Mock search results
    mock_result = MagicMock()
    mock_result.score = 0.9
    mock_result.payload = {
        "content": "Result",
        "document_id": "doc1",
        "chunk_index": 0,
        "filename": "test.md"
    }
    mock_qdrant_client.client.search.return_value = [mock_result]
    
    results = store.search_similar("query", top_k=1, document_id="doc1")
    
    assert len(results) == 1
    # Verify filter was applied
    call_args = mock_qdrant_client.client.search.call_args
    assert call_args[1]["query_filter"] is not None


def test_search_similar_with_score_threshold(mock_qdrant_client, mock_embedding_service):
    """Test search with score threshold"""
    store = VectorStore()
    
    mock_result = MagicMock()
    mock_result.score = 0.8
    mock_result.payload = {"content": "Result", "document_id": "doc1", "chunk_index": 0, "filename": "test.md"}
    mock_qdrant_client.client.search.return_value = [mock_result]
    
    results = store.search_similar("query", top_k=1, score_threshold=0.7)
    
    call_args = mock_qdrant_client.client.search.call_args
    assert call_args[1]["score_threshold"] == 0.7


def test_delete_document_success(mock_qdrant_client, mock_embedding_service):
    """Test successful document deletion"""
    store = VectorStore()
    
    result = store.delete_document("test-doc-id")
    
    assert result is True
    mock_qdrant_client.client.delete.assert_called_once()


def test_delete_document_failure(mock_qdrant_client, mock_embedding_service):
    """Test document deletion failure"""
    store = VectorStore()
    
    mock_qdrant_client.client.delete.side_effect = Exception("Delete failed")
    
    result = store.delete_document("test-doc-id")
    
    assert result is False


def test_get_document_chunks(mock_qdrant_client, mock_embedding_service):
    """Test getting document chunks"""
    store = VectorStore()
    
    mock_point = MagicMock()
    mock_point.payload = {
        "content": "Chunk content",
        "chunk_index": 0,
        "filename": "test.md",
        "document_id": "doc1"
    }
    
    mock_qdrant_client.client.scroll.return_value = ([mock_point], None)
    
    chunks = store.get_document_chunks("doc1")
    
    assert len(chunks) == 1
    assert chunks[0]["content"] == "Chunk content"


def test_get_document_chunks_empty(mock_qdrant_client, mock_embedding_service):
    """Test getting chunks for non-existent document"""
    store = VectorStore()
    
    mock_qdrant_client.client.scroll.return_value = ([], None)
    
    chunks = store.get_document_chunks("non-existent")
    
    assert len(chunks) == 0

