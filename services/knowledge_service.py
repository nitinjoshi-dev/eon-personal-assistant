"""
Knowledge Service

Business logic for knowledge base management.
"""

import structlog
from typing import List, Dict, Optional
from database.repositories.document_repository import DocumentRepository
from services.ingestion_service import IngestionService
from rag.vector_store import VectorStore
from uuid import UUID

logger = structlog.get_logger(__name__)


class KnowledgeService:
    """Service for managing knowledge base"""
    
    def __init__(self):
        self.ingestion_service = IngestionService()
        self.document_repo = DocumentRepository()
        self.vector_store = VectorStore()
    
    async def ingest_document(
        self,
        db,
        filename: str,
        content: str,
        file_type: str = "markdown"
    ) -> Dict:
        """Ingest a document"""
        return await self.ingestion_service.ingest_document(
            db=db,
            filename=filename,
            content=content,
            file_type=file_type
        )
    
    async def list_documents(self, db, limit: int = 100) -> List[Dict]:
        """List all documents"""
        documents = await self.document_repo.list_all(db, limit=limit)
        return [
            {
                "id": str(doc.id),
                "filename": doc.filename,
                "file_type": doc.file_type,
                "file_size": doc.file_size,
                "current_version": doc.current_version,
                "created_at": doc.created_at.isoformat(),
                "updated_at": doc.updated_at.isoformat()
            }
            for doc in documents
        ]
    
    async def delete_document(self, db, document_id: str) -> bool:
        """Delete a document"""
        try:
            doc_uuid = UUID(document_id)
            
            # Delete from vector store
            self.vector_store.delete_document(document_id)
            
            # Delete from database
            await self.document_repo.delete(db, doc_uuid)
            
            logger.info("Document deleted", document_id=document_id)
            return True
        
        except Exception as e:
            logger.error("Failed to delete document", document_id=document_id, error=str(e))
            return False
    
    async def get_document(self, db, document_id: str) -> Optional[Dict]:
        """Get document details"""
        try:
            doc = await self.document_repo.get_by_id(db, UUID(document_id))
            if doc:
                return {
                    "id": str(doc.id),
                    "filename": doc.filename,
                    "file_type": doc.file_type,
                    "file_size": doc.file_size,
                    "current_version": doc.current_version,
                    "created_at": doc.created_at.isoformat(),
                    "updated_at": doc.updated_at.isoformat()
                }
            return None
        except Exception as e:
            logger.error("Failed to get document", document_id=document_id, error=str(e))
            return None

