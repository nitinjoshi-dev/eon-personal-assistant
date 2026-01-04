"""
Comprehensive unit tests for retrieval engine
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
        store_instance.search_similar.return_value = []
        store_instance.build_context.return_value = ""
        mock.return_value = store_instance
        yield store_instance


def test_retrieve_with_custom_top_k(mock_vector_store):
    """Test retrieve with custom top_k"""
    engine = RetrievalEngine()
    
    engine.retrieve("query", top_k=10)
    
    call_args = mock_vector_store.search_similar.call_args
    assert call_args[1]["top_k"] == 10


def test_retrieve_empty_results(mock_vector_store):
    """Test retrieve with no results"""
    engine = RetrievalEngine()
    
    results = engine.retrieve("query")
    
    assert len(results) == 0


def test_build_context_single_chunk(mock_vector_store):
    """Test building context from single chunk"""
    engine = RetrievalEngine()
    
    chunks = [{
        "content": "Single chunk",
        "filename": "doc.md",
        "score": 0.95
    }]
    
    context = engine.build_context(chunks)
    
    assert "Single chunk" in context
    assert "doc.md" in context
    assert "0.950" in context  # Score formatted


def test_build_context_multiple_chunks(mock_vector_store):
    """Test building context from multiple chunks"""
    engine = RetrievalEngine()
    
    chunks = [
        {"content": "Chunk 1", "filename": "doc1.md", "score": 0.95},
        {"content": "Chunk 2", "filename": "doc2.md", "score": 0.85},
        {"content": "Chunk 3", "filename": "doc3.md", "score": 0.75}
    ]
    
    context = engine.build_context(chunks)
    
    assert "Chunk 1" in context
    assert "Chunk 2" in context
    assert "Chunk 3" in context
    assert "[1]" in context
    assert "[2]" in context
    assert "[3]" in context


def test_retrieve_and_build_context(mock_vector_store):
    """Test combined retrieve and build context"""
    mock_vector_store.search_similar.return_value = [
        {"content": "Result", "filename": "test.md", "score": 0.9}
    ]
    
    engine = RetrievalEngine()
    engine.vector_store = mock_vector_store
    
    context = engine.retrieve_and_build_context("query")
    
    # Should build context from retrieved chunks (not use mock's build_context)
    assert isinstance(context, str)
    assert "Result" in context
    assert "test.md" in context
    mock_vector_store.search_similar.assert_called_once()

