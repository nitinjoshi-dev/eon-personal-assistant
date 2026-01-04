"""
Ingestion Service

Handles document ingestion and processing pipeline.
"""

import uuid
import hashlib
from typing import Dict, Optional
import structlog
from rag.document_processor import DocumentProcessor
from rag.vector_store import VectorStore
from database.repositories.document_repository import DocumentRepository
from database.models import Document, DocumentVersion

logger = structlog.get_logger(__name__)


class IngestionService:
    """Service for ingesting documents into the knowledge base"""
    
    def __init__(self):
        self.document_processor = DocumentProcessor()
        self.vector_store = VectorStore()
        self.document_repo = DocumentRepository()
    
    async def ingest_document(
        self,
        db,
        filename: str,
        content: str,
        file_type: str = "markdown",
        version_number: Optional[int] = None
    ) -> Dict:
        """
        Ingest a document into the knowledge base
        
        Args:
            db: Database session
            filename: Document filename
            content: Document content
            file_type: File type (markdown, text, etc.)
            version_number: Optional version number for manual versioning
        
        Returns:
            Dict with document_id and metadata
        """
        logger.info("Ingesting document", filename=filename, content_length=len(content))
        
        # Calculate content hash
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        
        # Check if document already exists
        existing_doc = await self.document_repo.get_by_content_hash(db, content_hash)
        
        if existing_doc:
            logger.info("Document already exists", document_id=str(existing_doc.id), filename=filename)
            document_id = str(existing_doc.id)
        else:
            # Create new document
            document = Document(
                filename=filename,
                file_type=file_type,
                file_size=len(content.encode('utf-8')),
                content_hash=content_hash,
                current_version=1
            )
            db.add(document)
            await db.flush()
            await db.refresh(document)
            document_id = str(document.id)
            logger.info("New document created", document_id=document_id)
        
        # Process document into chunks
        if file_type == "markdown":
            chunks = self.document_processor.process_markdown(content, filename)
        else:
            chunks = self.document_processor.process_text(content, filename)
        
        # Store in vector store
        points_stored = self.vector_store.store_document(document_id, chunks)
        
        # Create document version
        doc_version = DocumentVersion(
            document_id=uuid.UUID(document_id),
            version_number=version_number or 1,
            content_hash=content_hash,
            file_size=len(content.encode('utf-8')),
            chunk_count=len(chunks),
            qdrant_collection=self.vector_store.collection_name
        )
        db.add(doc_version)
        await db.flush()
        
        logger.info(
            "Document ingested successfully",
            document_id=document_id,
            chunks=len(chunks),
            points_stored=points_stored
        )
        
        return {
            "document_id": document_id,
            "filename": filename,
            "chunks": len(chunks),
            "points_stored": points_stored,
            "version": doc_version.version_number
        }

