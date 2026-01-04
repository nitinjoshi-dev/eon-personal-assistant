"""
Chat Repository

Database operations for chat history.
"""

import structlog
from typing import Optional, List
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from database.models import ChatHistory
from database.connection import get_db_session

logger = structlog.get_logger(__name__)


class ChatRepository:
    """Repository for chat history operations"""
    
    async def create_message(
        self,
        db: AsyncSession,
        trace_id: str,
        role: str,
        content: str,
        model: Optional[str] = None,
        metadata: Optional[dict] = None
    ) -> ChatHistory:
        """
        Create a chat message in database
        
        Args:
            db: Database session
            trace_id: Request trace ID
            role: Message role ('user', 'assistant', 'system')
            content: Message content
            model: Model used (for assistant messages)
            metadata: Optional metadata dict
        
        Returns:
            Created ChatHistory instance
        """
        message = ChatHistory(
            trace_id=trace_id,
            role=role,
            content=content,
            model=model,
            meta=metadata  # Using 'meta' instead of 'metadata' to avoid SQLAlchemy conflict
        )
        db.add(message)
        await db.flush()  # Flush to get ID, but don't commit (FastAPI will handle it)
        await db.refresh(message)
        
        logger.debug(
            "Chat message saved",
            trace_id=trace_id,
            role=role,
            message_id=str(message.id)
        )
        
        return message
    
    async def get_history(
        self,
        db: AsyncSession,
        trace_id: Optional[str] = None,
        limit: int = 50
    ) -> List[ChatHistory]:
        """
        Get chat history
        
        Args:
            db: Database session
            trace_id: Optional trace ID to filter by
            limit: Maximum number of messages to return
        
        Returns:
            List of ChatHistory instances
        """
        query = select(ChatHistory)
        
        if trace_id:
            query = query.where(ChatHistory.trace_id == trace_id)
        
        query = query.order_by(ChatHistory.created_at.desc()).limit(limit)
        
        result = await db.execute(query)
        return result.scalars().all()

