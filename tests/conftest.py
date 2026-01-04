"""
Pytest configuration and fixtures
"""

import pytest
import sys
from unittest.mock import Mock, MagicMock
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.pool import StaticPool

# Mock heavy dependencies globally to avoid import issues
mock_qdrant = Mock()
mock_qdrant.models = Mock()
mock_qdrant.http = Mock()
mock_qdrant.http.models = Mock()

# Mock collections to be iterable
mock_collections = MagicMock()
mock_collection = MagicMock()
mock_collection.name = "documents"
mock_collections.collections = [mock_collection]
mock_qdrant_client_instance = MagicMock()
mock_qdrant_client_instance.get_collections.return_value = mock_collections
mock_qdrant_client_instance.create_collection.return_value = None
mock_qdrant_client_instance.get_collection.return_value = MagicMock(
    points_count=0,
    status="green",
    config=MagicMock(params=MagicMock(vectors=MagicMock(size=384, distance="Cosine")))
)
mock_qdrant.QdrantClient = Mock(return_value=mock_qdrant_client_instance)

sys.modules['qdrant_client'] = mock_qdrant
sys.modules['qdrant_client.models'] = mock_qdrant.models
sys.modules['qdrant_client.http'] = mock_qdrant.http
sys.modules['qdrant_client.http.models'] = mock_qdrant.http.models

sys.modules['litellm'] = Mock()
sys.modules['sentence_transformers'] = Mock()
sys.modules['langchain'] = Mock()
sys.modules['langchain.text_splitter'] = Mock()
sys.modules['langgraph'] = Mock()
sys.modules['langgraph.graph'] = Mock()


@pytest.fixture
def test_engine():
    """Create test database engine"""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    return engine


@pytest.fixture
async def test_session(test_engine):
    """Create test database session"""
    async_session = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False
    )
    
    async with async_session() as session:
        yield session
    
    await test_engine.dispose()


@pytest.fixture
async def db_session(test_session):
    """Alias for test_session for compatibility"""
    yield test_session
