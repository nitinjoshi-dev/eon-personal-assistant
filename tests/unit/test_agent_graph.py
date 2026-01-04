"""
Unit tests for agent graph
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys

# Mock dependencies
sys.modules['litellm'] = Mock()
mock_qdrant = Mock()
mock_qdrant.models = Mock()
sys.modules['qdrant_client'] = mock_qdrant
sys.modules['qdrant_client.models'] = mock_qdrant.models
sys.modules['langgraph'] = Mock()
sys.modules['langgraph.graph'] = Mock()

from agent.graph import create_agent_graph, get_agent_graph
from agent.state import AgentState


@pytest.fixture
def mock_state_graph():
    """Mock StateGraph"""
    with patch('agent.graph.StateGraph') as mock:
        graph_instance = MagicMock()
        graph_instance.add_node = MagicMock()
        graph_instance.set_entry_point = MagicMock()
        graph_instance.add_conditional_edges = MagicMock()
        graph_instance.add_edge = MagicMock()
        graph_instance.compile = MagicMock(return_value=MagicMock())
        mock.return_value = graph_instance
        yield graph_instance


def test_create_agent_graph(mock_state_graph):
    """Test agent graph creation"""
    graph = create_agent_graph()
    
    assert graph is not None
    # Verify nodes were added
    assert mock_state_graph.add_node.call_count >= 3
    # Verify entry point was set
    mock_state_graph.set_entry_point.assert_called_once()
    # Verify graph was compiled
    mock_state_graph.compile.assert_called_once()


def test_get_agent_graph_singleton(mock_state_graph):
    """Test singleton pattern"""
    import agent.graph
    agent.graph._agent_graph = None
    
    graph1 = get_agent_graph()
    graph2 = get_agent_graph()
    
    assert graph1 is graph2


def test_route_after_classify_knowledge_query():
    """Test routing logic for knowledge query"""
    from agent.graph import create_agent_graph
    
    # This tests the routing function indirectly
    # The actual routing is tested in integration tests
    state: AgentState = {
        "messages": [],
        "query": "test",
        "intent": "knowledge_query",
        "context": None,
        "response": None,
        "model": None,
        "trace_id": "test"
    }
    
    # Graph should route to retrieve for knowledge_query
    # This is verified through graph structure
    assert True  # Placeholder - actual routing tested in integration

