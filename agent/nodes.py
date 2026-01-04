"""
Agent Nodes

Node functions for LangGraph agent workflow.
"""

import structlog
from agent.state import AgentState
from agent.intent_classifier import IntentClassifier
from rag.retrieval_engine import RetrievalEngine
from models.litellm_wrapper import get_llm

logger = structlog.get_logger(__name__)

# Initialize services
classifier = IntentClassifier()
retrieval_engine = RetrievalEngine()


async def classify_intent(state: AgentState) -> AgentState:
    """Node: Classify user intent"""
    query = state["query"]
    
    intent = await classifier.classify(query)
    
    state["intent"] = intent
    logger.info("Intent node completed", intent=intent)
    
    return state


async def retrieve_context(state: AgentState) -> AgentState:
    """Node: Retrieve RAG context"""
    query = state["query"]
    
    # Retrieve relevant chunks
    chunks = retrieval_engine.retrieve(query)
    
    # Build context
    context = retrieval_engine.build_context(chunks)
    
    state["context"] = context
    logger.info(
        "Context retrieved",
        chunks=len(chunks),
        context_length=len(context) if context else 0
    )
    
    return state


async def generate_response(state: AgentState) -> AgentState:
    """Node: Generate final response"""
    query = state["query"]
    context = state.get("context", "")
    model = state.get("model")
    
    # Build prompt
    if context:
        prompt = f"""Use the following context to answer the user's question. If the context doesn't contain relevant information, say so.

Context:
{context}

User question: {query}

Answer:"""
    else:
        prompt = query
    
    messages = [{"role": "user", "content": prompt}]
    
    # Generate response
    llm = get_llm()
    response = await llm.generate(messages=messages, model=model)
    
    state["response"] = response
    logger.info("Response generated", response_length=len(response) if response else 0)
    
    return state

