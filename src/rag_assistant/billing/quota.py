"""Quota Manager - Enforce daily token limits per user."""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from rag_assistant.core.config import settings

try:
    from rag_assistant.db.redis import get_redis_client
    _get_redis_client: Callable[[], Awaitable[Any]] | None = get_redis_client
except ImportError:
    _get_redis_client = None

logger = logging.getLogger(__name__)


class QuotaExceededError(Exception):
    """Raised when user exceeds their daily token quota."""

    def __init__(
        self,
        user_id: str,
        limit: int,
        used: int,
        requested: int,
        reset_at: datetime,
    ) -> None:
        self.user_id = user_id
        self.limit = limit
        self.used = used
        self.requested = requested
        self.reset_at = reset_at
        super().__init__(
            f"Quota exceeded for user {user_id}: used {used}/{limit} tokens, "
            f"requested {requested}, resets at {reset_at.isoformat()}"
        )


@dataclass
class QuotaStatus:
    """Current quota status for a user."""

    user_id: str
    limit: int
    used: int
    remaining: int
    exceeded: bool
    reset_at: datetime
    retry_after: int  # seconds until reset

    def to_headers(self) -> dict[str, str]:
        """Convert to rate limit headers."""
        return {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
            "X-RateLimit-Reset": str(int(self.reset_at.timestamp())),
            "Retry-After": str(self.retry_after),
        }

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API response."""
        return {
            "user_id": self.user_id,
            "limit": self.limit,
            "used": self.used,
            "remaining": max(0, self.remaining),
            "exceeded": self.exceeded,
            "reset_at": self.reset_at.isoformat(),
            "retry_after": self.retry_after,
        }


class QuotaManager:
    """Manages daily token quotas per user using Redis."""

    def __init__(
        self,
        daily_token_limit: int | None = None,
    ) -> None:
        """
        Initialize the quota manager.

        Args:
            daily_token_limit: Daily token limit per user (default from settings).
            redis_client: Optional Redis client for testing (injected dependency).
        """
        self.daily_token_limit = daily_token_limit or settings.daily_token_limit_per_user
        self._redis_client = None

        logger.info("Initialized QuotaManager with daily limit: %d tokens", self.daily_token_limit)

    def _get_quota_key(self, user_id: str, day: date | str | None = None) -> str:
        """Generate Redis key for daily quota counter."""
        if day is None:
            day = date.today()
        elif isinstance(day, str):
            day = date.fromisoformat(day)
        return f"quota:{user_id}:{day.isoformat()}"

    def _get_reset_time(self, day: date | str | None = None) -> datetime:
        """Calculate the reset time (midnight UTC of next day)."""
        if day is None:
            day = date.today()
        elif isinstance(day, str):
            day = date.fromisoformat(day)
        # Reset at midnight UTC of the next day
        next_day = day + timedelta(days=1)
        return datetime.combine(next_day, datetime.min.time())

    async def _get_redis(self) -> Any:
        """Get Redis client (injected or from global)."""
        if self._redis_client is not None:
            return self._redis_client
        if _get_redis_client is None:
            raise RuntimeError("Redis client not available")
        return await _get_redis_client()

    async def check_quota(self, user_id: str, day: date | str | None = None) -> QuotaStatus:
        """
        Check current quota status for a user.

        Args:
            user_id: User identifier.
            day: Date to check (defaults to today). Can be date object or ISO format string.

        Returns:
            QuotaStatus with current usage and limits.
        """
        if day is None:
            day = date.today()
        elif isinstance(day, str):
            day = date.fromisoformat(day)
        key = self._get_quota_key(user_id, day)
        reset_at = self._get_reset_time(day)

        redis = await self._get_redis()

        # Get current usage
        used_str = await redis.get(key)
        used = int(used_str) if used_str else 0

        remaining = self.daily_token_limit - used
        exceeded = used >= self.daily_token_limit
        retry_after = int((reset_at - datetime.utcnow()).total_seconds())

        return QuotaStatus(
            user_id=user_id,
            limit=self.daily_token_limit,
            used=used,
            remaining=max(0, remaining),
            exceeded=exceeded,
            reset_at=reset_at,
            retry_after=max(0, retry_after),
        )

    async def consume_quota(self, user_id: str, tokens: int, day: date | str | None = None) -> QuotaStatus:
        """
        Consume tokens from user's quota.

        Args:
            user_id: User identifier.
            tokens: Number of tokens to consume.
            day: Date to consume from (defaults to today). Can be date object or ISO format string.

        Returns:
            Updated QuotaStatus.

        Raises:
            QuotaExceededError: If consuming would exceed the daily limit.
        """
        if not settings.cost_tracking_enabled:
            # Quota enforcement disabled
            return QuotaStatus(
                user_id=user_id,
                limit=self.daily_token_limit,
                used=0,
                remaining=self.daily_token_limit,
                exceeded=False,
                reset_at=self._get_reset_time(day),
                retry_after=0,
            )

        if day is None:
            day = date.today()
        elif isinstance(day, str):
            day = date.fromisoformat(day)
        key = self._get_quota_key(user_id, day)
        reset_at = self._get_reset_time(day)

        redis = await self._get_redis()

        # Get current usage
        used_str = await redis.get(key)
        used = int(used_str) if used_str else 0

        # Check if consumption would exceed limit
        new_used = used + tokens
        if new_used > self.daily_token_limit:
            raise QuotaExceededError(
                user_id=user_id,
                limit=self.daily_token_limit,
                used=used,
                requested=tokens,
                reset_at=reset_at,
            )

        # Increment counter
        # Use INCRBY for atomic increment
        await redis.incrby(key, tokens)

        # Set expiry if this is a new key (expire at end of day + 1 hour buffer)
        ttl = await redis.ttl(key)
        if ttl <= 0:
            # Key is new or expired, set expiry to end of next day
            seconds_until_reset = int((reset_at - datetime.utcnow()).total_seconds()) + 3600
            await redis.expire(key, seconds_until_reset)

        remaining = self.daily_token_limit - new_used
        retry_after = int((reset_at - datetime.utcnow()).total_seconds())

        logger.debug(
            "Consumed %d tokens for user %s: %d/%d used",
            tokens,
            user_id,
            new_used,
            self.daily_token_limit,
        )

        return QuotaStatus(
            user_id=user_id,
            limit=self.daily_token_limit,
            used=new_used,
            remaining=max(0, remaining),
            exceeded=False,
            reset_at=reset_at,
            retry_after=max(0, retry_after),
        )

    async def get_quota_status(self, user_id: str, day: date | None = None) -> dict[str, Any]:
        """
        Get quota status as dictionary for API response.

        Args:
            user_id: User identifier.
            day: Date to check (defaults to today).

        Returns:
            Dictionary with quota status.
        """
        status = await self.check_quota(user_id, day)
        return status.to_dict()

    async def reset_quota(self, user_id: str, day: date | str | None = None) -> bool:
        """
        Reset (delete) quota for a user on a specific day.

        Args:
            user_id: User identifier.
            day: Date to reset (defaults to today). Can be date object or ISO format string.

        Returns:
            True if data was deleted, False if no data existed.
        """
        if day is None:
            day = date.today()
        elif isinstance(day, str):
            day = date.fromisoformat(day)
        key = self._get_quota_key(user_id, day)

        redis = await self._get_redis()
        exists = await redis.exists(key)

        if exists:
            await redis.delete(key)
            logger.info("Reset quota for user %s on %s", user_id, day)
            return True

        return False


# Global instance
_quota_manager: QuotaManager | None = None


def get_quota_manager() -> QuotaManager:
    """Get or create the global quota manager instance."""
    global _quota_manager
    if _quota_manager is None:
        _quota_manager = QuotaManager()
    return _quota_manager


def reset_quota_manager() -> None:
    """Reset the global quota manager (for testing)."""
    global _quota_manager
    _quota_manager = None
