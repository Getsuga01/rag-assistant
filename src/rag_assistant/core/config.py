"""Application Configuration using Pydantic Settings."""

from functools import lru_cache

from pydantic import Field, PostgresDsn, RedisDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "RAG Document Assistant"
    app_version: str = "0.1.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # Database
    database_url: PostgresDsn = Field(
        default="postgresql://rag_user:rag_password@localhost:5432/rag_db",
        description="PostgreSQL connection URL with pgvector extension",
    )
    database_pool_size: int = 10
    database_max_overflow: int = 20

    # Redis
    redis_url: RedisDsn = Field(
        default="redis://localhost:6379/0",
        description="Redis connection URL for caching and rate limiting",
    )

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_batch_size: int = 32

    # LLM (Ollama or mock)
    llm_provider: str = Field(
        default="ollama", description="LLM provider: ollama, mock, openai, anthropic"
    )
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_timeout: int = 120

    # Mock LLM (for testing without Ollama)
    mock_llm_enabled: bool = False
    mock_llm_response: str = "This is a mock response from the RAG assistant."

    # RAG Settings
    chunk_size: int = 512
    chunk_overlap: int = 50
    retrieval_top_k: int = 5
    rerank_top_k: int = 3
    similarity_threshold: float = 0.7

    # Guardrails
    guardrails_enabled: bool = True
    pii_redaction_enabled: bool = True
    prompt_injection_detection_enabled: bool = True
    output_citation_required: bool = True

    # Cost Tracking & Quotas
    cost_tracking_enabled: bool = True
    daily_token_limit_per_user: int = 100000
    cost_per_1k_input_tokens: float = 0.001
    cost_per_1k_output_tokens: float = 0.002

    # Evaluation
    eval_golden_set_path: str = "tests/fixtures/golden_set.json"
    eval_source_recall_threshold: float = 0.80
    eval_answer_correctness_threshold: float = 0.75

    # Security
    secret_key: str = Field(
        default="change-me-in-production", description="Secret key for JWT/signing"
    )
    api_key_header: str = "X-API-Key"

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


def reset_settings() -> None:
    """Reset the cached settings (for testing)."""
    get_settings.cache_clear()


settings = get_settings()
