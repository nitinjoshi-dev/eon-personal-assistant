"""
Qdrant Client Wrapper

Manages Qdrant connection and collection operations.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, CollectionStatus
from qdrant_client.http import models
import structlog
from config.settings import settings
from typing import Optional

logger = structlog.get_logger(__name__)


class QdrantClientWrapper:
    """Wrapper for Qdrant client with collection management"""
    
    def __init__(self):
        self.client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            timeout=30.0
        )
        self.collection_name = settings.qdrant_collection
        self._ensure_collection()
    
    def _ensure_collection(self):
        """Ensure the collection exists, create if it doesn't"""
        try:
            # Check if collection exists
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name not in collection_names:
                logger.info(
                    "Creating Qdrant collection",
                    collection=self.collection_name,
                    dimension=settings.embedding_dimension
                )
                
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=settings.embedding_dimension,
                        distance=Distance.COSINE
                    )
                )
                logger.info("Qdrant collection created", collection=self.collection_name)
            else:
                logger.debug("Qdrant collection already exists", collection=self.collection_name)
        
        except Exception as e:
            logger.error(
                "Failed to ensure Qdrant collection",
                error=str(e),
                exc_info=True
            )
            raise
    
    def get_collection_info(self) -> Optional[dict]:
        """Get information about the collection"""
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "vectors_count": collection_info.points_count,
                "status": collection_info.status,
                "config": {
                    "vector_size": collection_info.config.params.vectors.size,
                    "distance": collection_info.config.params.vectors.distance
                }
            }
        except Exception as e:
            logger.error("Failed to get collection info", error=str(e))
            return None
    
    def health_check(self) -> bool:
        """Check if Qdrant is accessible"""
        try:
            self.client.get_collections()
            return True
        except Exception as e:
            logger.warning("Qdrant health check failed", error=str(e))
            return False


# Singleton instance
_qdrant_client: Optional[QdrantClientWrapper] = None


def get_qdrant_client() -> QdrantClientWrapper:
    """Get Qdrant client singleton instance"""
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClientWrapper()
    return _qdrant_client

