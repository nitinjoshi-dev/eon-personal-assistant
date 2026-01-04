"""
Configuration Settings

Centralized configuration using pydantic-settings.
Loads from environment variables and .env file.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import List


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False
    )
    
    # Application
    app_env: str = Field(default="development", description="Application environment")
    debug: bool = Field(default=True, description="Debug mode")
    log_level: str = Field(default="INFO", description="Logging level")
    
    # FastAPI
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    reload: bool = Field(default=True, description="Hot reload")
    
    # CORS
    cors_origins: str = Field(
        default="http://localhost:3000,http://localhost:8000", 
        description="Comma-separated CORS origins"
    )
    
    # PostgreSQL
    postgres_host: str = Field(default="localhost", description="PostgreSQL host")
    postgres_port: int = Field(default=5432, description="PostgreSQL port")
    postgres_db: str = Field(default="eon_db", description="PostgreSQL database")
    postgres_user: str = Field(default="eon_user", description="PostgreSQL user")
    postgres_password: str = Field(default="change_me", description="PostgreSQL password")
    
    # Qdrant
    qdrant_host: str = Field(default="localhost", description="Qdrant host")
    qdrant_port: int = Field(default=6333, description="Qdrant port")
    qdrant_collection: str = Field(default="documents", description="Qdrant collection name")
    
    # Models
    default_model: str = Field(default="ollama/llama3", description="Default LLM model")
    fallback_model: str = Field(default="gpt-3.5-turbo", description="Fallback model")
    default_temperature: float = Field(default=0.7, description="Default temperature")
    default_max_tokens: int = Field(default=2000, description="Default max tokens")
    
    # Ollama
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama base URL")
    
    # API Keys (optional)
    openai_api_key: str = Field(default="", description="OpenAI API key")
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    
    # Embeddings
    embedding_model: str = Field(default="all-MiniLM-L6-v2", description="Embedding model")
    embedding_dimension: int = Field(default=384, description="Embedding dimension")
    
    # RAG
    chunk_size: int = Field(default=800, description="Text chunk size")
    chunk_overlap: int = Field(default=150, description="Chunk overlap")
    top_k_results: int = Field(default=5, description="Top K results for RAG")
    relevance_threshold: float = Field(default=0.7, description="Relevance threshold")
    
    # Monitoring
    prometheus_enabled: bool = Field(default=True, description="Enable Prometheus metrics")
    metrics_port: int = Field(default=8000, description="Metrics port")
    
    @property
    def database_url(self) -> str:
        """Sync database URL for Alembic"""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
    
    @property
    def async_database_url(self) -> str:
        """Async database URL for SQLAlchemy async"""
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
    
    @property
    def sql_echo(self) -> bool:
        """Enable SQL logging in debug mode"""
        return self.debug and self.log_level == "DEBUG"
    
    @property
    def cors_origins_list(self) -> List[str]:
        """Parse CORS origins from comma-separated string"""
        return [origin.strip() for origin in self.cors_origins.split(",")]


# Singleton instance
settings = Settings()

