"""
Document Repository

Database operations for documents.
"""

import structlog
from typing import Optional, List
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from database.models import Document, DocumentVersion
from uuid import UUID

logger = structlog.get_logger(__name__)


class DocumentRepository:
    """Repository for document operations"""
    
    async def get_by_content_hash(self, db: AsyncSession, content_hash: str) -> Optional[Document]:
        """Get document by content hash"""
        result = await db.execute(
            select(Document).where(Document.content_hash == content_hash)
        )
        return result.scalar_one_or_none()
    
    async def get_by_id(self, db: AsyncSession, document_id: UUID) -> Optional[Document]:
        """Get document by ID"""
        result = await db.execute(
            select(Document).where(Document.id == document_id)
        )
        return result.scalar_one_or_none()
    
    async def list_all(self, db: AsyncSession, limit: int = 100) -> List[Document]:
        """List all documents"""
        result = await db.execute(
            select(Document).order_by(Document.created_at.desc()).limit(limit)
        )
        return result.scalars().all()
    
    async def delete(self, db: AsyncSession, document_id: UUID) -> bool:
        """Delete document and its versions"""
        document = await self.get_by_id(db, document_id)
        if document:
            await db.delete(document)
            await db.flush()
            return True
        return False

