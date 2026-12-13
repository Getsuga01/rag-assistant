"""Redis Client Management."""

from redis.asyncio import ConnectionPool, Redis
from redis.exceptions import RedisError

from rag_assistant.core.config import settings

_redis_pool: ConnectionPool | None = None
_redis_client: Redis | None = None


def get_redis_pool() -> ConnectionPool:
    """Get or create the Redis connection pool."""
    global _redis_pool
    if _redis_pool is None:
        _redis_pool = ConnectionPool.from_url(
            str(settings.redis_url),
            max_connections=20,
            decode_responses=True,
        )
    return _redis_pool


def get_redis_client() -> Redis:
    """Get or create the Redis client."""
    global _redis_client
    if _redis_client is None:
        _redis_client = Redis(connection_pool=get_redis_pool())
    return _redis_client


async def close_redis_connections():
    """Close all Redis connections."""
    global _redis_client, _redis_pool
    if _redis_client is not None:
        await _redis_client.close()
        _redis_client = None
    if _redis_pool is not None:
        await _redis_pool.disconnect()
        _redis_pool = None


async def check_redis_connection() -> bool:
    """Check if Redis is accessible."""
    try:
        client = get_redis_client()
        await client.ping()
        return True
    except RedisError:
        return False
