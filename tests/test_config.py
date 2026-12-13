"""Tests for Configuration Module."""

from rag_assistant.core.config import Settings


def test_settings_defaults():
    """Test settings have correct defaults."""
    settings = Settings()

    assert settings.app_name == "RAG Document Assistant"
    assert settings.app_version == "0.1.0"
    assert settings.debug is False
    assert settings.host == "0.0.0.0"
    assert settings.port == 8000
    assert settings.llm_provider == "ollama"
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_dimension == 384


def test_settings_from_env(monkeypatch):
    """Test settings can be overridden via environment variables."""
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("PORT", "9000")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("MOCK_LLM_ENABLED", "true")

    settings = Settings()

    assert settings.debug is True
    assert settings.port == 9000
    assert settings.llm_provider == "mock"
    assert settings.mock_llm_enabled is True


def test_database_url_validation():
    """Test database URL validation."""
    settings = Settings(database_url="postgresql://user:pass@localhost:5432/db")
    assert str(settings.database_url) == "postgresql://user:pass@localhost:5432/db"


def test_redis_url_validation():
    """Test Redis URL validation."""
    settings = Settings(redis_url="redis://localhost:6379/1")
    assert str(settings.redis_url) == "redis://localhost:6379/1"


def test_cors_origins_list():
    """Test CORS origins are parsed as list."""
    settings = Settings(cors_origins=["http://localhost:3000", "http://localhost:8080"])
    assert settings.cors_origins == ["http://localhost:3000", "http://localhost:8080"]


def test_settings_extra_fields_ignored():
    """Test extra fields are ignored (extra='ignore')."""
    settings = Settings(unknown_field="should_be_ignored")
    assert not hasattr(settings, "unknown_field")
