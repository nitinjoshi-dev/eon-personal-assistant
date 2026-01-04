"""
Unit tests for embedding service
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys

# Mock sentence_transformers before importing
sys.modules['sentence_transformers'] = Mock()
from rag.embedding_service import EmbeddingService, get_embedding_service


@pytest.fixture
def mock_sentence_transformer():
    """Mock SentenceTransformer"""
    with patch('rag.embedding_service.SentenceTransformer') as mock:
        mock_instance = MagicMock()
        # Mock encode to return numpy-like array
        mock_instance.encode.return_value = [[0.1] * 384]  # 384-dim vector
        mock.return_value = mock_instance
        yield mock_instance


def test_embedding_service_init(mock_sentence_transformer):
    """Test embedding service initialization"""
    service = EmbeddingService()
    assert service.model_name is not None
    assert service.model is not None


def test_generate_embedding(mock_sentence_transformer):
    """Test single embedding generation"""
    service = EmbeddingService()
    
    # Mock encode to return proper format
    import numpy as np
    mock_sentence_transformer.encode.return_value = np.array([0.1] * 384)
    
    embedding = service.generate_embedding("test text")
    
    assert isinstance(embedding, list)
    assert len(embedding) == 384
    mock_sentence_transformer.encode.assert_called_once_with("test text", normalize_embeddings=True)


def test_generate_embeddings_batch(mock_sentence_transformer):
    """Test batch embedding generation"""
    service = EmbeddingService()
    
    # Mock encode to return multiple embeddings
    import numpy as np
    mock_sentence_transformer.encode.return_value = np.array([
        [0.1] * 384,
        [0.2] * 384
    ])
    
    embeddings = service.generate_embeddings(["text1", "text2"])
    
    assert isinstance(embeddings, list)
    assert len(embeddings) == 2
    assert len(embeddings[0]) == 384
    assert len(embeddings[1]) == 384


def test_get_embedding_service_singleton():
    """Test singleton pattern"""
    # Clear singleton
    import rag.embedding_service
    rag.embedding_service._embedding_service = None
    
    service1 = get_embedding_service()
    service2 = get_embedding_service()
    
    assert service1 is service2

