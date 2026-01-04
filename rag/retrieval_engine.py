"""
RAG Retrieval Engine

Retrieves relevant context for queries using vector similarity search.
"""

import structlog
from typing import List, Dict, Optional
from rag.vector_store import VectorStore
from config.settings import settings

logger = structlog.get_logger(__name__)


class RetrievalEngine:
    """Engine for retrieving relevant context for RAG"""
    
    def __init__(self):
        self.vector_store = VectorStore()
        self.top_k = settings.top_k_results
        self.relevance_threshold = settings.relevance_threshold
    
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        Retrieve relevant chunks for query
        
        Args:
            query: Search query
            top_k: Number of results (defaults to config)
        
        Returns:
            List of relevant chunks with scores
        """
        top_k = top_k or self.top_k
        
        logger.info("Retrieving relevant chunks", query_length=len(query), top_k=top_k)
        
        # Search vector store
        results = self.vector_store.search_similar(
            query=query,
            top_k=top_k,
            score_threshold=self.relevance_threshold
        )
        
        logger.info("Retrieval completed", results_count=len(results))
        return results
    
    def build_context(self, chunks: List[Dict]) -> str:
        """
        Build context string from chunks for LLM
        
        Args:
            chunks: List of chunk dictionaries
        
        Returns:
            Formatted context string
        """
        if not chunks:
            return ""
        
        context_parts = ["Relevant information from knowledge base:\n\n"]
        
        for idx, chunk in enumerate(chunks, 1):
            filename = chunk.get("filename", "unknown")
            content = chunk.get("content", "")
            score = chunk.get("score", 0.0)
            
            context_parts.append(
                f"[{idx}] From {filename} (relevance: {score:.3f}):\n{content}\n\n"
            )
        
        return "".join(context_parts)
    
    def retrieve_and_build_context(self, query: str, top_k: Optional[int] = None) -> str:
        """
        Retrieve chunks and build context in one call
        
        Args:
            query: Search query
            top_k: Number of results
        
        Returns:
            Formatted context string
        """
        chunks = self.retrieve(query, top_k=top_k)
        return self.build_context(chunks)

