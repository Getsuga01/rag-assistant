"""Cost Tracker - Track token usage and estimated costs per user per day."""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from rag_assistant.core.config import settings

try:
    from rag_assistant.db.redis import get_redis_client
    _get_redis_client: Callable[[], Awaitable[Any]] | None = get_redis_client
except ImportError:
    _get_redis_client = None

logger = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    """Token usage statistics."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float = 0.0
    request_count: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """Add two TokenUsage objects."""
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated_cost=self.estimated_cost + other.estimated_cost,
            request_count=self.request_count + other.request_count,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for Redis storage."""
        return {
            "input_tokens": str(self.input_tokens),
            "output_tokens": str(self.output_tokens),
            "total_tokens": str(self.total_tokens),
            "estimated_cost": str(self.estimated_cost),
            "request_count": str(self.request_count),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TokenUsage":
        """Create TokenUsage from dictionary."""
        return cls(
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            estimated_cost=float(data.get("estimated_cost", 0.0)),
            request_count=int(data.get("request_count", 0)),
        )


@dataclass
class DailyUsage:
    """Daily usage for a specific date."""

    date: date
    usage: TokenUsage

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "date": self.date.isoformat(),
            "usage": self.usage.to_dict(),
        }


class CostTracker:
    """Tracks token usage and costs per user per day using Redis."""

    # Redis key prefixes
    USAGE_KEY_PREFIX = "usage"
    COST_KEY_PREFIX = "cost"

    def __init__(
        self,
        cost_per_1k_input_tokens: float | None = None,
        cost_per_1k_output_tokens: float | None = None,
        redis_client: Any = None,
    ) -> None:
        """
        Initialize the cost tracker.

        Args:
            cost_per_1k_input_tokens: Cost per 1000 input tokens (default from settings).
            cost_per_1k_output_tokens: Cost per 1000 output tokens (default from settings).
            redis_client: Optional Redis client for testing (injected dependency).
        """
        self.cost_per_1k_input = cost_per_1k_input_tokens or settings.cost_per_1k_input_tokens
        self.cost_per_1k_output = cost_per_1k_output_tokens or settings.cost_per_1k_output_tokens
        self._redis_client = redis_client

        logger.info(
            "Initialized CostTracker: input=$%.6f/1k, output=$%.6f/1k",
            self.cost_per_1k_input,
            self.cost_per_1k_output,
        )

    async def _get_redis(self) -> Any:
        """Get Redis client (injected or from global)."""
        if self._redis_client is not None:
            return self._redis_client
        if _get_redis_client is None:
            raise RuntimeError("Redis client not available")
        return await _get_redis_client()

    def _get_usage_key(self, user_id: str, day: date) -> str:
        """Generate Redis key for daily usage."""
        if isinstance(day, str):
            day = date.fromisoformat(day)
        return f"{self.USAGE_KEY_PREFIX}:{user_id}:{day.isoformat()}"

    def _get_history_key(self, user_id: str) -> str:
        """Generate Redis key for user's usage history (set of dates)."""
        return f"{self.USAGE_KEY_PREFIX}:{user_id}:history"

    async def track_usage(
        self,
        user_id: str,
        input_tokens: int,
        output_tokens: int,
        day: date | None = None,
    ) -> TokenUsage:
        """
        Track token usage for a user on a specific day.

        Args:
            user_id: User identifier.
            input_tokens: Number of input tokens.
            output_tokens: Number of output tokens.
            day: Date to track (defaults to today).

        Returns:
            Updated TokenUsage for the day.
        """
        if not settings.cost_tracking_enabled:
            return TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                estimated_cost=self.estimate_cost(input_tokens, output_tokens),
                request_count=1,
            )

        day = day or date.today()
        key = self._get_usage_key(user_id, day)
        history_key = self._get_history_key(user_id)

        redis = await self._get_redis()

        # Get current usage
        current_data = await redis.hgetall(key)
        current_usage = TokenUsage.from_dict(current_data) if current_data else TokenUsage()

        # Calculate cost
        cost = self.estimate_cost(input_tokens, output_tokens)

        # Update usage
        current_usage.input_tokens += input_tokens
        current_usage.output_tokens += output_tokens
        current_usage.total_tokens += input_tokens + output_tokens
        current_usage.estimated_cost += cost
        current_usage.request_count += 1

        # Save to Redis
        await redis.hset(key, mapping=current_usage.to_dict())
        await redis.expire(key, 86400 * 31)  # Expire after 31 days

        # Add day to history set
        await redis.sadd(history_key, day.isoformat())
        await redis.expire(history_key, 86400 * 365)  # Expire after 1 year

        logger.debug(
            "Tracked usage for user %s on %s: %d input, %d output, $%.6f",
            user_id,
            day,
            input_tokens,
            output_tokens,
            cost,
        )

        return current_usage

    async def get_daily_usage(self, user_id: str, day: date | str | None = None) -> TokenUsage:
        """
        Get token usage for a user on a specific day.

        Args:
            user_id: User identifier.
            day: Date to query (defaults to today). Can be date object or ISO format string.

        Returns:
            TokenUsage for the day (zeros if no data).
        """
        if day is None:
            day = date.today()
        elif isinstance(day, str):
            day = date.fromisoformat(day)
        key = self._get_usage_key(user_id, day)

        redis = await self._get_redis()
        data = await redis.hgetall(key)

        if not data:
            return TokenUsage()

        return TokenUsage.from_dict(data)

    async def get_usage_history(
        self,
        user_id: str,
        days: int = 30,
    ) -> list[DailyUsage]:
        """
        Get usage history for a user over the last N days.

        Args:
            user_id: User identifier.
            days: Number of days to look back.

        Returns:
            List of DailyUsage sorted by date (newest first).
        """
        history_key = self._get_history_key(user_id)
        redis = await self._get_redis()

        # Get all dates from history
        date_strings = await redis.smembers(history_key)

        # Filter to last N days and sort
        cutoff = date.today()
        valid_dates = []
        for ds in date_strings:
            try:
                d = date.fromisoformat(ds.decode() if isinstance(ds, bytes) else ds)
                if (cutoff - d).days < days:
                    valid_dates.append(d)
            except ValueError:
                continue

        valid_dates.sort(reverse=True)

        # Fetch usage for each date
        history = []
        for d in valid_dates:
            usage = await self.get_daily_usage(user_id, d)
            history.append(DailyUsage(date=d, usage=usage))

        return history

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        Estimate cost for given token counts.

        Args:
            input_tokens: Number of input tokens.
            output_tokens: Number of output tokens.

        Returns:
            Estimated cost in dollars.
        """
        input_cost = (input_tokens / 1000) * self.cost_per_1k_input
        output_cost = (output_tokens / 1000) * self.cost_per_1k_output
        return input_cost + output_cost

    async def get_user_summary(self, user_id: str, days: int = 30) -> dict[str, Any]:
        """
        Get a summary of user's usage and costs.

        Args:
            user_id: User identifier.
            days: Number of days to include.

        Returns:
            Summary dictionary.
        """
        history = await self.get_usage_history(user_id, days)

        total_input = sum(d.usage.input_tokens for d in history)
        total_output = sum(d.usage.output_tokens for d in history)
        total_tokens = sum(d.usage.total_tokens for d in history)
        total_cost = sum(d.usage.estimated_cost for d in history)
        total_requests = sum(d.usage.request_count for d in history)

        return {
            "user_id": user_id,
            "period_days": days,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_tokens": total_tokens,
            "total_cost": round(total_cost, 6),
            "total_requests": total_requests,
            "average_daily_cost": round(total_cost / max(len(history), 1), 6),
            "average_daily_tokens": round(total_tokens / max(len(history), 1), 2),
            "daily_breakdown": [d.to_dict() for d in history],
        }

    async def reset_daily_usage(self, user_id: str, day: date | str | None = None) -> bool:
        """
        Reset (delete) daily usage for a user.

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
        key = self._get_usage_key(user_id, day)
        history_key = self._get_history_key(user_id)

        redis = await self._get_redis()

        # Check if key exists
        exists = await redis.exists(key)
        if exists:
            await redis.delete(key)
            await redis.srem(history_key, day.isoformat())
            logger.info("Reset usage for user %s on %s", user_id, day)
            return True

        return False


# Global instance
_cost_tracker: CostTracker | None = None


def get_cost_tracker() -> CostTracker:
    """Get or create the global cost tracker instance."""
    global _cost_tracker
    if _cost_tracker is None:
        _cost_tracker = CostTracker()
    return _cost_tracker


def reset_cost_tracker() -> None:
    """Reset the global cost tracker (for testing)."""
    global _cost_tracker
    _cost_tracker = None
