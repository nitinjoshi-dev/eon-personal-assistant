"""
Intent Classifier

Classifies user queries to determine if RAG retrieval is needed.
"""

import structlog
from models.litellm_wrapper import get_llm

logger = structlog.get_logger(__name__)


class IntentClassifier:
    """Classifies user intent for routing decisions"""
    
    def __init__(self):
        self.llm = get_llm()
    
    async def classify(self, query: str) -> str:
        """
        Classify user intent
        
        Args:
            query: User query text
        
        Returns:
            'knowledge_query' or 'general_chat'
        """
        prompt = f"""Classify the following user query as either 'knowledge_query' or 'general_chat'.

A knowledge_query is a question that requires specific factual information that might be in a knowledge base.
A general_chat is casual conversation, greetings, or general questions.

User query: {query}

Respond with only 'knowledge_query' or 'general_chat'."""

        messages = [{"role": "user", "content": prompt}]
        
        try:
            response = await self.llm.generate(
                messages=messages,
                temperature=0.0,
                max_tokens=20
            )
            
            # Parse response
            intent = response.strip().lower()
            if "knowledge" in intent:
                intent = "knowledge_query"
            else:
                intent = "general_chat"
            
            logger.info("Intent classified", query_length=len(query), intent=intent)
            return intent
        
        except Exception as e:
            logger.warning("Intent classification failed, defaulting to general_chat", error=str(e))
            return "general_chat"

