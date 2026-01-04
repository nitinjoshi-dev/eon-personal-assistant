"""
Agent Graph

LangGraph state graph for agent orchestration.
"""

from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.nodes import classify_intent, retrieve_context, generate_response
import structlog

logger = structlog.get_logger(__name__)


def create_agent_graph():
    """Create the agent state graph"""
    
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("classify", classify_intent)
    workflow.add_node("retrieve", retrieve_context)
    workflow.add_node("generate", generate_response)
    
    # Add edges
    workflow.set_entry_point("classify")
    
    # Conditional routing based on intent
    def route_after_classify(state: AgentState) -> str:
        intent = state.get("intent", "general_chat")
        if intent == "knowledge_query":
            return "retrieve"
        else:
            return "generate"
    
    workflow.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "retrieve": "retrieve",
            "generate": "generate"
        }
    )
    
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    
    compiled = workflow.compile()
    logger.info("Agent graph created and compiled")
    
    return compiled


# Singleton instance
_agent_graph = None


def get_agent_graph():
    """Get agent graph singleton instance"""
    global _agent_graph
    if _agent_graph is None:
        _agent_graph = create_agent_graph()
    return _agent_graph

