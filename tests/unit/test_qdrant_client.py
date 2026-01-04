"""
Unit tests for Qdrant client wrapper
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys

# Mock qdrant_client before importing (already done in conftest, but ensure here too)
mock_qdrant = Mock()
mock_qdrant.models = Mock()
mock_qdrant.http = Mock()
mock_qdrant.http.models = Mock()
sys.modules['qdrant_client'] = mock_qdrant
sys.modules['qdrant_client.models'] = mock_qdrant.models
sys.modules['qdrant_client.http'] = mock_qdrant.http
sys.modules['qdrant_client.http.models'] = mock_qdrant.http.models

from rag.qdrant_client import QdrantClientWrapper, get_qdrant_client


@pytest.fixture
def mock_qdrant_client():
    """Mock QdrantClient"""
    with patch('rag.qdrant_client.QdrantClient') as mock:
        client_instance = MagicMock()
        
        # Mock get_collections
        mock_collection = MagicMock()
        mock_collection.name = "documents"
        client_instance.get_collections.return_value = MagicMock(
            collections=[mock_collection]
        )
        
        # Mock create_collection
        client_instance.create_collection.return_value = None
        
        # Mock get_collection
        collection_info = MagicMock()
        collection_info.points_count = 100
        collection_info.status = "green"
        collection_info.config = MagicMock()
        collection_info.config.params = MagicMock()
        collection_info.config.params.vectors = MagicMock()
        collection_info.config.params.vectors.size = 384
        collection_info.config.params.vectors.distance = "Cosine"
        client_instance.get_collection.return_value = collection_info
        
        mock.return_value = client_instance
        yield client_instance


def test_qdrant_client_init(mock_qdrant_client):
    """Test Qdrant client initialization"""
    wrapper = QdrantClientWrapper()
    assert wrapper.client is not None
    assert wrapper.collection_name == "documents"


def test_ensure_collection_exists(mock_qdrant_client):
    """Test collection creation when it doesn't exist"""
    # Mock collection doesn't exist
    mock_qdrant_client.get_collections.return_value = MagicMock(collections=[])
    
    wrapper = QdrantClientWrapper()
    
    # Should create collection
    mock_qdrant_client.create_collection.assert_called_once()


def test_get_collection_info(mock_qdrant_client):
    """Test getting collection information"""
    wrapper = QdrantClientWrapper()
    
    info = wrapper.get_collection_info()
    
    assert info is not None
    assert info["name"] == "documents"
    assert info["vectors_count"] == 100
    assert "status" in info
    assert "config" in info


def test_health_check_healthy(mock_qdrant_client):
    """Test health check when Qdrant is healthy"""
    wrapper = QdrantClientWrapper()
    
    is_healthy = wrapper.health_check()
    
    assert is_healthy is True
    mock_qdrant_client.get_collections.assert_called()


def test_health_check_unhealthy(mock_qdrant_client):
    """Test health check when Qdrant is unhealthy"""
    mock_qdrant_client.get_collections.side_effect = Exception("Connection failed")
    
    wrapper = QdrantClientWrapper()
    
    is_healthy = wrapper.health_check()
    
    assert is_healthy is False


def test_get_qdrant_client_singleton():
    """Test singleton pattern"""
    import rag.qdrant_client
    rag.qdrant_client._qdrant_client = None
    
    client1 = get_qdrant_client()
    client2 = get_qdrant_client()
    
    assert client1 is client2

