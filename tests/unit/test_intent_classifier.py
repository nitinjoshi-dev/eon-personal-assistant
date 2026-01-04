"""
Unit tests for intent classifier
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock, MagicMock
import sys

# Mock litellm before importing
sys.modules['litellm'] = Mock()

from agent.intent_classifier import IntentClassifier


@pytest.fixture
def mock_llm():
    """Mock LiteLLM wrapper"""
    with patch('agent.intent_classifier.get_llm') as mock:
        llm_instance = MagicMock()
        llm_instance.generate = AsyncMock(return_value="knowledge_query")
        mock.return_value = llm_instance
        yield llm_instance


@pytest.mark.asyncio
async def test_classify_knowledge_query(mock_llm):
    """Test classifying knowledge query"""
    classifier = IntentClassifier()
    
    intent = await classifier.classify("What is the capital of France?")
    
    assert intent == "knowledge_query"
    mock_llm.generate.assert_called_once()


@pytest.mark.asyncio
async def test_classify_general_chat(mock_llm):
    """Test classifying general chat"""
    mock_llm.generate.return_value = "general_chat"
    classifier = IntentClassifier()
    
    intent = await classifier.classify("Hello, how are you?")
    
    assert intent == "general_chat"


@pytest.mark.asyncio
async def test_classify_fallback_on_error(mock_llm):
    """Test fallback to general_chat on error"""
    mock_llm.generate.side_effect = Exception("LLM error")
    classifier = IntentClassifier()
    
    intent = await classifier.classify("test query")
    
    assert intent == "general_chat"


@pytest.mark.asyncio
async def test_classify_with_knowledge_keyword(mock_llm):
    """Test that 'knowledge' keyword triggers knowledge_query"""
    mock_llm.generate.return_value = "This is a knowledge query"
    classifier = IntentClassifier()
    
    intent = await classifier.classify("What is knowledge?")
    
    assert intent == "knowledge_query"

