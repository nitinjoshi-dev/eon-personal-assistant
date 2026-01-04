"""
Chat Service

Business logic for processing chat messages.
"""

import structlog
from typing import Optional
from models.litellm_wrapper import get_llm
from database.repositories.chat_repository import ChatRepository
from api.middleware.trace_id import get_trace_id

logger = structlog.get_logger(__name__)


class ChatService:
    """Service for processing chat messages"""
    
    def __init__(self):
        self.llm = get_llm()
        self.chat_repo = ChatRepository()
    
    async def process_chat(
        self,
        db,
        message: str,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> dict:
        """
        Process a chat message and return response
        
        Args:
            db: Database session
            message: User message
            model: Optional model override
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
        
        Returns:
            Dict with response and metadata
        """
        trace_id = get_trace_id()
        
        logger.info(
            "Processing chat message",
            message_length=len(message),
            model=model
        )
        
        # Build messages for LLM
        messages = [
            {"role": "user", "content": message}
        ]
        
        try:
            # Generate response
            response = await self.llm.generate(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False
            )
            
            # Determine which model was actually used
            actual_model = model or self.llm.default_model
            
            # Save to database
            await self._save_chat_history(
                db=db,
                trace_id=trace_id,
                user_message=message,
                assistant_response=response,
                model=actual_model
            )
            
            logger.info(
                "Chat message processed",
                response_length=len(response),
                model=actual_model
            )
            
            return {
                "response": response,
                "model": actual_model,
                "trace_id": trace_id
            }
        
        except Exception as e:
            logger.error(
                "Failed to process chat message",
                error=str(e),
                exc_info=True
            )
            raise
    
    async def _save_chat_history(
        self,
        db,
        trace_id: str,
        user_message: str,
        assistant_response: str,
        model: str
    ):
        """Save chat messages to database"""
        try:
            # Save user message
            await self.chat_repo.create_message(
                db=db,
                trace_id=trace_id,
                role="user",
                content=user_message,
                model=None
            )
            
            # Save assistant response
            await self.chat_repo.create_message(
                db=db,
                trace_id=trace_id,
                role="assistant",
                content=assistant_response,
                model=model
            )
            
            logger.debug("Chat history saved", trace_id=trace_id)
        
        except Exception as e:
            logger.error(
                "Failed to save chat history",
                error=str(e),
                exc_info=True
            )
            # Don't fail the request if history save fails

