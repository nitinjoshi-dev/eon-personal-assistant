"""
Document Processor

Processes documents (Markdown) into chunks for vector storage.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List, Dict
import hashlib
import structlog
from config.settings import settings

logger = structlog.get_logger(__name__)


class DocumentProcessor:
    """Processes documents into chunks"""
    
    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        logger.debug(
            "Document processor initialized",
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )
    
    def process_markdown(self, content: str, filename: str) -> List[Dict]:
        """
        Process markdown document into chunks
        
        Args:
            content: Markdown content as string
            filename: Source filename
        
        Returns:
            List of chunk dictionaries with metadata
        """
        logger.info("Processing markdown document", filename=filename, content_length=len(content))
        
        # Split into chunks
        chunks = self.splitter.split_text(content)
        
        logger.info("Document split into chunks", filename=filename, chunk_count=len(chunks))
        
        # Create chunk metadata
        processed_chunks = []
        for idx, chunk in enumerate(chunks):
            chunk_hash = hashlib.sha256(chunk.encode()).hexdigest()
            processed_chunks.append({
                "content": chunk,
                "chunk_index": idx,
                "filename": filename,
                "chunk_hash": chunk_hash,
                "chunk_length": len(chunk)
            })
        
        return processed_chunks
    
    def process_text(self, content: str, filename: str) -> List[Dict]:
        """
        Process plain text document into chunks
        
        Args:
            content: Text content as string
            filename: Source filename
        
        Returns:
            List of chunk dictionaries with metadata
        """
        # For now, treat text same as markdown
        return self.process_markdown(content, filename)

