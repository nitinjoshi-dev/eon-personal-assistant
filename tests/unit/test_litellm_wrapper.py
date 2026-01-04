"""
Unit tests for LiteLLM wrapper
"""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock, Mock
import sys

# Mock litellm before importing the wrapper to avoid SSL issues
sys.modules['litellm'] = Mock()
from models.litellm_wrapper import LiteLLMWrapper, get_llm


@pytest.fixture
def llm_wrapper():
    """Create a LiteLLM wrapper instance"""
    return LiteLLMWrapper()


@pytest.mark.asyncio
async def test_generate_completion(llm_wrapper):
    """Test non-streaming completion"""
    messages = [{"role": "user", "content": "Hello"}]
    
    # Mock litellm.acompletion
    mock_response = MagicMock()
    mock_choice = MagicMock()
    mock_message = MagicMock()
    mock_message.content = "Hello! How can I help you?"
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    
    with patch('models.litellm_wrapper.litellm.acompletion', new_callable=AsyncMock) as mock_completion:
        mock_completion.return_value = mock_response
        
        response = await llm_wrapper.generate(messages, model="ollama/llama2")
        assert response == "Hello! How can I help you?"
        mock_completion.assert_called_once()


@pytest.mark.asyncio
async def test_generate_completion_with_default_model(llm_wrapper):
    """Test that default model is used when not specified"""
    messages = [{"role": "user", "content": "Hello"}]
    
    mock_response = MagicMock()
    mock_choice = MagicMock()
    mock_message = MagicMock()
    mock_message.content = "Response"
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    
    with patch('models.litellm_wrapper.litellm.acompletion', new_callable=AsyncMock) as mock_completion:
        mock_completion.return_value = mock_response
        
        response = await llm_wrapper.generate(messages)
        # Should use default model
        call_args = mock_completion.call_args
        assert call_args[1]['model'] == llm_wrapper.default_model


@pytest.mark.asyncio
async def test_streaming_completion(llm_wrapper):
    """Test streaming completion"""
    messages = [{"role": "user", "content": "Hello"}]
    
    # Mock streaming response
    chunk1 = MagicMock()
    chunk1.choices = [MagicMock(delta=MagicMock(content="Hello"))]
    chunk2 = MagicMock()
    chunk2.choices = [MagicMock(delta=MagicMock(content=" there"))]
    chunk3 = MagicMock()
    chunk3.choices = [MagicMock(delta=MagicMock(content="!"))]
    
    async def mock_stream():
        yield chunk1
        yield chunk2
        yield chunk3
    
    with patch('models.litellm_wrapper.litellm.acompletion', new_callable=AsyncMock) as mock_completion:
        mock_completion.return_value = mock_stream()
        
        stream = await llm_wrapper.generate(messages, model="ollama/llama2", stream=True)
        
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
        
        assert chunks == ["Hello", " there", "!"]


@pytest.mark.asyncio
async def test_fallback_on_error(llm_wrapper):
    """Test fallback to alternative model on error"""
    messages = [{"role": "user", "content": "Hello"}]
    
    # First call fails, second succeeds
    mock_response = MagicMock()
    mock_choice = MagicMock()
    mock_message = MagicMock()
    mock_message.content = "Fallback response"
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    
    with patch('models.litellm_wrapper.litellm.acompletion', new_callable=AsyncMock) as mock_completion:
        mock_completion.side_effect = [
            Exception("Model not available"),
            mock_response
        ]
        
        response = await llm_wrapper.generate(messages, model="invalid/model")
        assert response == "Fallback response"
        # Should have been called twice (original + fallback)
        assert mock_completion.call_count == 2


@pytest.mark.asyncio
async def test_model_availability_check_available(llm_wrapper):
    """Test model availability check when model is available"""
    mock_response = MagicMock()
    mock_choice = MagicMock()
    mock_message = MagicMock()
    mock_message.content = "test"
    mock_choice.message = mock_message
    mock_response.choices = [mock_choice]
    
    with patch('models.litellm_wrapper.litellm.acompletion', new_callable=AsyncMock) as mock_completion:
        mock_completion.return_value = mock_response
        
        is_available = await llm_wrapper.check_model_availability("ollama/llama2")
        assert is_available is True


@pytest.mark.asyncio
async def test_model_availability_check_unavailable(llm_wrapper):
    """Test model availability check when model is not available"""
    with patch('models.litellm_wrapper.litellm.acompletion', new_callable=AsyncMock) as mock_completion:
        mock_completion.side_effect = Exception("Model not found")
        
        is_available = await llm_wrapper.check_model_availability("invalid/model")
        assert is_available is False


def test_get_model_info(llm_wrapper):
    """Test getting model information"""
    info = llm_wrapper.get_model_info("ollama/llama2")
    assert info["model"] == "ollama/llama2"
    assert info["provider"] == "ollama"
    assert info["model_name"] == "llama2"
    assert info["supports_streaming"] is True


def test_get_model_info_openai_format(llm_wrapper):
    """Test getting model info for OpenAI format (no provider prefix)"""
    info = llm_wrapper.get_model_info("gpt-4")
    assert info["model"] == "gpt-4"
    assert info["provider"] == "openai"  # Default provider
    assert info["model_name"] == "gpt-4"


def test_get_llm_singleton():
    """Test that get_llm returns singleton instance"""
    instance1 = get_llm()
    instance2 = get_llm()
    assert instance1 is instance2

