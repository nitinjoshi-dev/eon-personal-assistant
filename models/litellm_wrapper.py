"""
LiteLLM Wrapper

Unified interface for local and API-based LLM models.
"""

import litellm
from typing import AsyncIterator, Dict, Any, Optional, Union
import structlog
from config.settings import settings

logger = structlog.get_logger(__name__)

# Configure LiteLLM
litellm.set_verbose = settings.debug
litellm.drop_params = True  # Drop unsupported params

# Configure Ollama base URL
if settings.ollama_base_url:
    litellm.api_base = settings.ollama_base_url


class LiteLLMWrapper:
    """
    Wrapper for LiteLLM to provide unified model interface
    
    Supports:
    - Local models via Ollama
    - API models (OpenAI, Anthropic, Gemini)
    - Streaming and non-streaming responses
    - Automatic fallback on errors
    """
    
    def __init__(self):
        self.default_model = settings.default_model
        self.fallback_model = settings.fallback_model
        self._setup_api_keys()
        self._setup_ollama()
    
    def _setup_api_keys(self):
        """Set up API keys for various providers"""
        if settings.openai_api_key:
            litellm.openai_key = settings.openai_api_key
        if settings.anthropic_api_key:
            litellm.anthropic_key = settings.anthropic_api_key
        if settings.gemini_api_key:
            litellm.gemini_key = settings.gemini_api_key
    
    def _setup_ollama(self):
        """Configure Ollama connection"""
        if settings.ollama_base_url:
            # LiteLLM uses custom_llm_provider for Ollama
            # The model string format is: ollama/model-name
            pass  # Configuration handled via model string format
    
    async def generate(
        self,
        messages: list[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[str, AsyncIterator[str]]:
        """
        Generate completion from model
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            model: Model identifier (e.g., 'ollama/llama2', 'gpt-4')
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream response
            **kwargs: Additional model-specific parameters
        
        Returns:
            Complete response or async iterator of chunks
        """
        model = model or self.default_model
        max_tokens = max_tokens or settings.default_max_tokens
        
        logger.info(
            "Generating completion",
            model=model,
            message_count=len(messages),
            stream=stream
        )
        
        try:
            if stream:
                return self._stream_completion(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs
                )
            else:
                return await self._complete(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs
                )
        
        except Exception as e:
            logger.error(
                "Model generation failed",
                model=model,
                error=str(e),
                exc_info=True
            )
            
            # Try fallback model if configured
            if self.fallback_model and model != self.fallback_model:
                logger.warning(
                    "Retrying with fallback model",
                    fallback_model=self.fallback_model
                )
                return await self.generate(
                    messages=messages,
                    model=self.fallback_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=stream,
                    **kwargs
                )
            
            raise
    
    async def _complete(
        self,
        messages: list[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: Optional[int],
        **kwargs
    ) -> str:
        """Non-streaming completion"""
        response = await litellm.acompletion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        content = response.choices[0].message.content
        
        logger.info(
            "Completion generated",
            model=model,
            response_length=len(content) if content else 0
        )
        
        return content or ""
    
    async def _stream_completion(
        self,
        messages: list[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: Optional[int],
        **kwargs
    ) -> AsyncIterator[str]:
        """Streaming completion"""
        response = await litellm.acompletion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs
        )
        
        async for chunk in response:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content
    
    async def check_model_availability(self, model: str) -> bool:
        """
        Check if a model is available
        
        Args:
            model: Model identifier
        
        Returns:
            True if model is available, False otherwise
        """
        try:
            # Try a simple completion with minimal tokens
            response = await litellm.acompletion(
                model=model,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=1,
                timeout=5.0  # Short timeout for availability check
            )
            return True
        except Exception as e:
            logger.warning(
                "Model not available",
                model=model,
                error=str(e)
            )
            return False
    
    def get_model_info(self, model: str) -> Dict[str, Any]:
        """
        Get information about a model
        
        Args:
            model: Model identifier
        
        Returns:
            Dict with model metadata
        """
        # Parse model string (format: provider/model-name)
        parts = model.split("/")
        provider = parts[0] if len(parts) > 1 else "openai"  # Default to OpenAI
        model_name = parts[1] if len(parts) > 1 else model
        
        return {
            "model": model,
            "provider": provider,
            "model_name": model_name,
            "supports_streaming": True,  # LiteLLM supports streaming for most models
        }


# Singleton instance
_llm_instance: Optional[LiteLLMWrapper] = None


def get_llm() -> LiteLLMWrapper:
    """Get LiteLLM singleton instance"""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LiteLLMWrapper()
    return _llm_instance

