"""Pytest Configuration and Fixtures."""

import asyncio
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock

import pytest
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from rag_assistant.core.config import Settings


@pytest.fixture(scope="session")
def event_loop():
    """Create an event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    """Test settings override."""
    return Settings(
        database_url="postgresql+asyncpg://rag_user:rag_password@localhost:5432/rag_db",
        redis_url="redis://localhost:6379/1",
        debug=True,
        mock_llm_enabled=True,
        guardrails_enabled=False,
        cost_tracking_enabled=False,
    )


@pytest.fixture
async def mock_db_session() -> AsyncGenerator[AsyncMock, None]:
    """Mock database session for unit tests."""
    session = AsyncMock(spec=AsyncSession)
    session.execute = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.close = AsyncMock()
    yield session


@pytest.fixture
async def mock_redis_client() -> AsyncGenerator[AsyncMock, None]:
    """Mock Redis client for unit tests."""
    client = AsyncMock(spec=Redis)
    client.ping = AsyncMock(return_value=True)
    client.get = AsyncMock(return_value=None)
    client.set = AsyncMock(return_value=True)
    client.incr = AsyncMock(return_value=1)
    client.expire = AsyncMock(return_value=True)
    client.delete = AsyncMock(return_value=True)
    yield client


@pytest.fixture
def sample_document() -> dict:
    """Sample document for testing."""
    return {
        "id": "test-doc-1",
        "title": "Test Document",
        "content": "This is a test document for RAG ingestion. It contains some sample text that will be chunked and embedded.",
        "source": "test",
        "tags": ["test", "sample"],
        "user_id": "test-user",
    }


@pytest.fixture
def sample_chunks() -> list:
    """Sample document chunks for testing."""
    return [
        {
            "id": "chunk-1",
            "document_id": "test-doc-1",
            "chunk_index": 0,
            "content": "This is a test document for RAG ingestion.",
            "embedding": [0.1] * 384,
        },
        {
            "id": "chunk-2",
            "document_id": "test-doc-1",
            "chunk_index": 1,
            "content": "It contains some sample text that will be chunked and embedded.",
            "embedding": [0.2] * 384,
        },
    ]


@pytest.fixture
def golden_set_sample() -> list:
    """Sample golden set for evaluation testing."""
    return [
        {
            "id": "gs-1",
            "question": "What is the capital of Brazil?",
            "expected_answer": "The capital of Brazil is Brasília.",
            "expected_sources": ["doc-1"],
            "category": "geography",
            "difficulty": "easy",
        },
        {
            "id": "gs-2",
            "question": "What is the largest planet?",
            "expected_answer": "Jupiter is the largest planet in our solar system.",
            "expected_sources": ["doc-2"],
            "category": "astronomy",
            "difficulty": "easy",
        },
    ]
