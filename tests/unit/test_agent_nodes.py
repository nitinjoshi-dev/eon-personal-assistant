"""
Unit tests for agent nodes
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock, MagicMock
import sys

# Mock dependencies
sys.modules['litellm'] = Mock()
mock_qdrant = Mock()
mock_qdrant.models = Mock()
sys.modules['qdrant_client'] = mock_qdrant
sys.modules['qdrant_client.models'] = mock_qdrant.models

from agent.nodes import classify_intent, retrieve_context, generate_response
from agent.state import AgentState


@pytest.fixture
def mock_classifier():
    """Mock IntentClassifier"""
    with patch('agent.nodes.classifier') as mock:
        classifier_instance = MagicMock()
        classifier_instance.classify = AsyncMock(return_value="knowledge_query")
        mock.classify = classifier_instance.classify
        yield classifier_instance


@pytest.fixture
def mock_retrieval_engine():
    """Mock RetrievalEngine"""
    with patch('agent.nodes.retrieval_engine') as mock:
        engine_instance = MagicMock()
        engine_instance.retrieve.return_value = [
            {"content": "Context chunk", "score": 0.9, "filename": "test.md"}
        ]
        engine_instance.build_context.return_value = "Retrieved context"
        mock.retrieve = engine_instance.retrieve
        mock.build_context = engine_instance.build_context
        yield engine_instance


@pytest.fixture
def mock_llm():
    """Mock LiteLLM"""
    with patch('agent.nodes.get_llm') as mock:
        llm_instance = MagicMock()
        llm_instance.generate = AsyncMock(return_value="Generated response")
        mock.return_value = llm_instance
        yield llm_instance


@pytest.mark.asyncio
async def test_classify_intent_node(mock_classifier):
    """Test classify intent node"""
    state: AgentState = {
        "messages": [],
        "query": "What is the capital?",
        "intent": None,
        "context": None,
        "response": None,
        "model": None,
        "trace_id": "test-trace"
    }
    
    result = await classify_intent(state)
    
    assert result["intent"] == "knowledge_query"
    assert result["query"] == "What is the capital?"


@pytest.mark.asyncio
async def test_retrieve_context_node(mock_retrieval_engine):
    """Test retrieve context node"""
    state: AgentState = {
        "messages": [],
        "query": "test query",
        "intent": "knowledge_query",
        "context": None,
        "response": None,
        "model": None,
        "trace_id": "test-trace"
    }
    
    result = await retrieve_context(state)
    
    assert result["context"] == "Retrieved context"
    assert result["intent"] == "knowledge_query"


@pytest.mark.asyncio
async def test_generate_response_with_context(mock_llm):
    """Test generate response node with context"""
    state: AgentState = {
        "messages": [],
        "query": "test query",
        "intent": "knowledge_query",
        "context": "Some context here",
        "response": None,
        "model": "ollama/llama2",
        "trace_id": "test-trace"
    }
    
    result = await generate_response(state)
    
    assert result["response"] == "Generated response"
    assert "context" in mock_llm.generate.call_args[1]["messages"][0]["content"].lower()


@pytest.mark.asyncio
async def test_generate_response_without_context(mock_llm):
    """Test generate response node without context"""
    state: AgentState = {
        "messages": [],
        "query": "Hello",
        "intent": "general_chat",
        "context": None,
        "response": None,
        "model": None,
        "trace_id": "test-trace"
    }
    
    result = await generate_response(state)
    
    assert result["response"] == "Generated response"
    # Should use query directly without context
    assert mock_llm.generate.called

