"""
Unit tests for RAG retrieval engine
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys

# Mock dependencies
mock_qdrant = Mock()
mock_qdrant.models = Mock()
sys.modules['qdrant_client'] = mock_qdrant
sys.modules['qdrant_client.models'] = mock_qdrant.models

from rag.retrieval_engine import RetrievalEngine


@pytest.fixture
def mock_vector_store():
    """Mock VectorStore"""
    with patch('rag.retrieval_engine.VectorStore') as mock:
        store_instance = MagicMock()
        store_instance.search_similar.return_value = [
            {
                "content": "Relevant chunk 1",
                "score": 0.95,
                "filename": "doc1.md",
                "document_id": "doc1",
                "chunk_index": 0
            },
            {
                "content": "Relevant chunk 2",
                "score": 0.85,
                "filename": "doc1.md",
                "document_id": "doc1",
                "chunk_index": 1
            }
        ]
        mock.return_value = store_instance
        yield store_instance


def test_retrieval_engine_init(mock_vector_store):
    """Test retrieval engine initialization"""
    engine = RetrievalEngine()
    assert engine.vector_store is not None
    assert engine.top_k > 0
    assert engine.relevance_threshold > 0


def test_retrieve(mock_vector_store):
    """Test retrieving relevant chunks"""
    engine = RetrievalEngine()
    
    results = engine.retrieve("test query", top_k=2)
    
    assert len(results) == 2
    assert results[0]["content"] == "Relevant chunk 1"
    assert results[0]["score"] == 0.95
    # Check that search_similar was called (document_id=None is default, may not be in call)
    mock_vector_store.search_similar.assert_called_once()
    call_args = mock_vector_store.search_similar.call_args
    assert call_args[1]["query"] == "test query"
    assert call_args[1]["top_k"] == 2


def test_build_context(mock_vector_store):
    """Test building context from chunks"""
    engine = RetrievalEngine()
    
    chunks = [
        {
            "content": "Chunk 1",
            "filename": "doc1.md",
            "score": 0.95
        },
        {
            "content": "Chunk 2",
            "filename": "doc2.md",
            "score": 0.85
        }
    ]
    
    context = engine.build_context(chunks)
    
    assert isinstance(context, str)
    assert "Chunk 1" in context
    assert "Chunk 2" in context
    assert "doc1.md" in context
    assert "doc2.md" in context
    assert "relevance" in context.lower()


def test_build_context_empty(mock_vector_store):
    """Test building context with empty chunks"""
    engine = RetrievalEngine()
    
    context = engine.build_context([])
    
    assert context == ""


def test_retrieve_and_build_context(mock_vector_store):
    """Test combined retrieve and build context"""
    engine = RetrievalEngine()
    
    context = engine.retrieve_and_build_context("test query", top_k=2)
    
    assert isinstance(context, str)
    assert len(context) > 0
    assert "Relevant chunk" in context
    mock_vector_store.search_similar.assert_called_once()

