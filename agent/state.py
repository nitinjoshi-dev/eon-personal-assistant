"""
Agent State

State definition for LangGraph agent.
"""

from typing import TypedDict, List, Optional


class AgentState(TypedDict):
    """State passed through the agent graph"""
    messages: List[dict]  # Chat messages
    query: str  # User query
    intent: Optional[str]  # Classified intent
    context: Optional[str]  # Retrieved RAG context
    response: Optional[str]  # Generated response
    model: Optional[str]  # Model to use
    trace_id: str  # Request trace ID

