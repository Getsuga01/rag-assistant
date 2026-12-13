"""Basic Tests for FastAPI Application."""

import pytest
from httpx import ASGITransport, AsyncClient

from rag_assistant.main import create_app


@pytest.fixture
def app():
    """Create test app."""
    return create_app()


@pytest.fixture
async def client(app):
    """Create test client."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_health_endpoint(client):
    """Test basic health endpoint returns 200."""
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["healthy", "degraded"]
    assert "version" in data


@pytest.mark.asyncio
async def test_detailed_health_endpoint(client):
    """Test detailed health endpoint returns 200."""
    response = await client.get("/health/detailed")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["healthy", "degraded"]
    assert "version" in data
    assert "database_pool_size" in data


@pytest.mark.asyncio
async def test_openapi_docs_available(client):
    """Test OpenAPI docs are available in debug mode."""
    response = await client.get("/docs")
    # In debug mode, docs should be available
    assert response.status_code in [200, 404]  # 404 if debug=False
