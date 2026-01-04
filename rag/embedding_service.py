"""
Embedding Service

Generates embeddings using sentence-transformers.
"""

from sentence_transformers import SentenceTransformer
import structlog
from config.settings import settings
from typing import List

logger = structlog.get_logger(__name__)


class EmbeddingService:
    """Service for generating text embeddings"""
    
    def __init__(self):
        self.model_name = settings.embedding_model
        logger.info("Loading embedding model", model=self.model_name)
        self.model = SentenceTransformer(self.model_name)
        logger.info("Embedding model loaded", model=self.model_name, dimension=settings.embedding_dimension)
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for single text
        
        Args:
            text: Input text
        
        Returns:
            List of floats representing the embedding vector
        """
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for batch of texts
        
        Args:
            texts: List of input texts
        
        Returns:
            List of embedding vectors
        """
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return [emb.tolist() for emb in embeddings]


# Singleton instance
_embedding_service: EmbeddingService = None


def get_embedding_service() -> EmbeddingService:
    """Get embedding service singleton instance"""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service

