"""Health Check Endpoints."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from rag_assistant.core.config import settings
from rag_assistant.db.redis import get_redis_client
from rag_assistant.db.session import get_db_session

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Health check response model."""

    status: str
    version: str
    database: str
    redis: str
    llm_provider: str


class DetailedHealthResponse(HealthResponse):
    """Detailed health check response model."""

    database_pool_size: int
    redis_connected: bool
    embedding_model: str


@router.get("/health", response_model=HealthResponse)
async def health_check(
    db: AsyncSession = Depends(get_db_session),
    redis: Redis = Depends(get_redis_client),
) -> HealthResponse:
    """Basic health check endpoint."""
    # Check database
    db_status = "healthy"
    try:
        await db.execute("SELECT 1")
    except Exception:
        db_status = "unhealthy"

    # Check Redis
    redis_status = "healthy"
    try:
        await redis.ping()
    except Exception:
        redis_status = "unhealthy"

    overall_status = (
        "healthy" if db_status == "healthy" and redis_status == "healthy" else "degraded"
    )

    return HealthResponse(
        status=overall_status,
        version=settings.app_version,
        database=db_status,
        redis=redis_status,
        llm_provider=settings.llm_provider,
    )


@router.get("/health/detailed", response_model=DetailedHealthResponse)
async def detailed_health_check(
    db: AsyncSession = Depends(get_db_session),
    redis: Redis = Depends(get_redis_client),
) -> DetailedHealthResponse:
    """Detailed health check with connection pool info."""
    # Check database
    db_status = "healthy"
    try:
        await db.execute("SELECT 1")
    except Exception:
        db_status = "unhealthy"

    # Check Redis
    redis_connected = True
    redis_status = "healthy"
    try:
        await redis.ping()
    except Exception:
        redis_connected = False
        redis_status = "unhealthy"

    overall_status = (
        "healthy" if db_status == "healthy" and redis_status == "healthy" else "degraded"
    )

    return DetailedHealthResponse(
        status=overall_status,
        version=settings.app_version,
        database=db_status,
        redis=redis_status,
        llm_provider=settings.llm_provider,
        database_pool_size=settings.database_pool_size,
        redis_connected=redis_connected,
        embedding_model=settings.embedding_model,
    )
