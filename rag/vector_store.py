"""
Vector Store

Stores and retrieves document embeddings in Qdrant.
"""

from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue
from typing import List, Dict, Optional
import uuid
import structlog
from rag.qdrant_client import get_qdrant_client
from rag.embedding_service import get_embedding_service

logger = structlog.get_logger(__name__)


class VectorStore:
    """Manages vector storage and retrieval in Qdrant"""
    
    def __init__(self):
        self.qdrant_client = get_qdrant_client()
        self.embedding_service = get_embedding_service()
        self.collection_name = self.qdrant_client.collection_name
    
    def store_document(self, document_id: str, chunks: List[Dict]) -> int:
        """
        Store document chunks with embeddings in Qdrant
        
        Args:
            document_id: Unique document identifier
            chunks: List of chunk dictionaries with content and metadata
        
        Returns:
            Number of points stored
        """
        logger.info(
            "Storing document in vector store",
            document_id=document_id,
            chunk_count=len(chunks)
        )
        
        points = []
        
        for chunk in chunks:
            # Generate embedding
            embedding = self.embedding_service.generate_embedding(chunk["content"])
            
            # Create point
            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload={
                    "document_id": document_id,
                    "chunk_index": chunk["chunk_index"],
                    "content": chunk["content"],
                    "filename": chunk["filename"],
                    "chunk_hash": chunk.get("chunk_hash", ""),
                    "chunk_length": chunk.get("chunk_length", len(chunk["content"]))
                }
            )
            points.append(point)
        
        # Batch upsert
        try:
            self.qdrant_client.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            logger.info(
                "Document stored successfully",
                document_id=document_id,
                points_stored=len(points)
            )
            
            return len(points)
        
        except Exception as e:
            logger.error(
                "Failed to store document",
                document_id=document_id,
                error=str(e),
                exc_info=True
            )
            raise
    
    def search_similar(
        self,
        query: str,
        top_k: int = 5,
        document_id: Optional[str] = None,
        score_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Search for similar documents/chunks
        
        Args:
            query: Search query text
            top_k: Number of results to return
            document_id: Optional filter by document ID
            score_threshold: Optional minimum similarity score
        
        Returns:
            List of similar chunks with scores
        """
        logger.info(
            "Searching similar documents",
            query_length=len(query),
            top_k=top_k
        )
        
        # Generate query embedding
        query_embedding = self.embedding_service.generate_embedding(query)
        
        # Build filter if document_id provided
        query_filter = None
        if document_id:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id)
                    )
                ]
            )
        
        try:
            # Search
            results = self.qdrant_client.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                query_filter=query_filter,
                score_threshold=score_threshold
            )
            
            # Format results
            similar_chunks = []
            for result in results:
                similar_chunks.append({
                    "content": result.payload.get("content", ""),
                    "score": result.score,
                    "document_id": result.payload.get("document_id"),
                    "chunk_index": result.payload.get("chunk_index"),
                    "filename": result.payload.get("filename", ""),
                    "metadata": {
                        "chunk_hash": result.payload.get("chunk_hash"),
                        "chunk_length": result.payload.get("chunk_length")
                    }
                })
            
            logger.info(
                "Search completed",
                results_count=len(similar_chunks)
            )
            
            return similar_chunks
        
        except Exception as e:
            logger.error(
                "Failed to search similar documents",
                error=str(e),
                exc_info=True
            )
            raise
    
    def delete_document(self, document_id: str) -> bool:
        """
        Delete all chunks for a document
        
        Args:
            document_id: Document ID to delete
        
        Returns:
            True if successful
        """
        logger.info("Deleting document from vector store", document_id=document_id)
        
        try:
            self.qdrant_client.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id)
                        )
                    ]
                )
            )
            
            logger.info("Document deleted successfully", document_id=document_id)
            return True
        
        except Exception as e:
            logger.error(
                "Failed to delete document",
                document_id=document_id,
                error=str(e),
                exc_info=True
            )
            return False
    
    def get_document_chunks(self, document_id: str) -> List[Dict]:
        """
        Get all chunks for a document
        
        Args:
            document_id: Document ID
        
        Returns:
            List of chunks
        """
        try:
            results = self.qdrant_client.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id)
                        )
                    ]
                ),
                limit=1000  # Adjust if needed
            )
            
            chunks = []
            for point in results[0]:  # results is tuple (points, next_page_offset)
                chunks.append({
                    "content": point.payload.get("content", ""),
                    "chunk_index": point.payload.get("chunk_index"),
                    "filename": point.payload.get("filename", ""),
                    "metadata": point.payload
                })
            
            return chunks
        
        except Exception as e:
            logger.error(
                "Failed to get document chunks",
                document_id=document_id,
                error=str(e)
            )
            return []

