"""
Chat Routes

API endpoints for chat functionality.
"""

from fastapi import APIRouter, HTTPException, status, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
import structlog
import json
from typing import AsyncIterator
from api.models.chat import ChatRequest, ChatResponse
from services.chat_service import ChatService
from agent.graph import get_agent_graph
from agent.state import AgentState
from api.middleware.trace_id import get_trace_id
from database.connection import get_db_session

router = APIRouter()
logger = structlog.get_logger(__name__)
chat_service = ChatService()


@router.post("/chat/sync", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def chat_sync(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db_session)
):
    """
    Synchronous chat endpoint
    
    Send a message and receive a complete response (no streaming).
    Chat history is automatically saved to the database.
    """
    try:
        result = await chat_service.process_chat(
            db=db,
            message=request.message,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        
        # Commit the transaction
        await db.commit()
        
        return ChatResponse(**result)
    
    except Exception as e:
        await db.rollback()
        logger.error("Chat request failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process chat: {str(e)}"
        )


@router.post("/chat", status_code=status.HTTP_200_OK)
async def chat_stream(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db_session)
):
    """
    Streaming chat endpoint with Server-Sent Events (SSE)
    
    Send a message and receive a streaming response.
    Uses LangGraph agent with RAG when appropriate.
    """
    trace_id = get_trace_id()
    
    try:
        # Initialize agent state
        initial_state: AgentState = {
            "messages": [{"role": "user", "content": request.message}],
            "query": request.message,
            "intent": None,
            "context": None,
            "response": None,
            "model": request.model,
            "trace_id": trace_id
        }
        
        # Get agent graph
        graph = get_agent_graph()
        
        # Stream response
        async def generate_stream() -> AsyncIterator[str]:
            full_response = ""
            
            try:
                # Run agent graph
                final_state = await graph.ainvoke(initial_state)
                response = final_state.get("response", "")
                
                # Stream response in chunks
                chunk_size = 10  # Characters per chunk
                for i in range(0, len(response), chunk_size):
                    chunk = response[i:i + chunk_size]
                    full_response += chunk
                    
                    # Send SSE chunk
                    data = json.dumps({"chunk": chunk, "done": False})
                    yield f"data: {data}\n\n"
                
                # Send final message
                final_data = json.dumps({"chunk": "", "done": True, "trace_id": trace_id})
                yield f"data: {final_data}\n\n"
                
                # Save to database
                await chat_service._save_chat_history(
                    db=db,
                    trace_id=trace_id,
                    user_message=request.message,
                    assistant_response=full_response,
                    model=request.model or chat_service.llm.default_model
                )
                await db.commit()
                
            except Exception as e:
                logger.error("Streaming error", error=str(e), exc_info=True)
                error_data = json.dumps({"error": str(e), "done": True})
                yield f"data: {error_data}\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Trace-ID": trace_id
            }
        )
    
    except Exception as e:
        await db.rollback()
        logger.error("Chat stream request failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process chat: {str(e)}"
        )
