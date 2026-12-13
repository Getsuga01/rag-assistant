"""Tests for Cost Tracking and Quota Enforcement."""

from datetime import date
from unittest.mock import AsyncMock

import pytest

from rag_assistant.billing.cost_tracker import CostTracker, TokenUsage
from rag_assistant.billing.quota import QuotaExceededError, QuotaManager


class TestCostTracker:
    """Tests for cost tracking functionality."""

    @pytest.fixture
    def mock_redis(self):
        """Mock Redis client."""
        client = AsyncMock()
        client.get = AsyncMock(return_value=None)
        client.set = AsyncMock(return_value=True)
        client.incr = AsyncMock(return_value=1)
        client.expire = AsyncMock(return_value=True)
        client.hget = AsyncMock(return_value=None)
        client.hset = AsyncMock(return_value=True)
        client.hgetall = AsyncMock(return_value={})
        client.delete = AsyncMock(return_value=True)
        client.exists = AsyncMock(return_value=0)
        client.sadd = AsyncMock(return_value=True)
        client.smembers = AsyncMock(return_value=set())
        client.incrby = AsyncMock(return_value=1)
        client.ttl = AsyncMock(return_value=-1)
        client.keys = AsyncMock(return_value=[])
        return client

    @pytest.fixture
    def cost_tracker(self, mock_redis):
        """Create a CostTracker instance with mocked Redis."""
        return CostTracker(redis_client=mock_redis)

    @pytest.mark.asyncio
    async def test_track_usage_records_tokens_and_cost(self, cost_tracker, mock_redis):
        """Test that tracking usage records tokens and estimated cost."""
        user_id = "test-user"
        input_tokens = 1000
        output_tokens = 500

        await cost_tracker.track_usage(user_id, input_tokens, output_tokens)

        # Verify Redis was called to store usage
        assert mock_redis.hset.called or mock_redis.set.called

    @pytest.mark.asyncio
    async def test_get_daily_usage_returns_token_usage(self, cost_tracker, mock_redis):
        """Test getting daily usage returns TokenUsage object."""
        user_id = "test-user"
        today = date.today()

        # Mock Redis to return stored usage data
        mock_redis.hgetall.return_value = {
            "input_tokens": "1000",
            "output_tokens": "500",
            "total_tokens": "1500",
            "estimated_cost": "0.002",
            "request_count": "5",
        }

        usage = await cost_tracker.get_daily_usage(user_id, today)

        assert isinstance(usage, TokenUsage)
        assert usage.input_tokens == 1000
        assert usage.output_tokens == 500
        assert usage.total_tokens == 1500
        assert usage.estimated_cost == 0.002

    @pytest.mark.asyncio
    async def test_get_daily_usage_zero_when_no_data(self, cost_tracker, mock_redis):
        """Test getting daily usage returns zeros when no data exists."""
        user_id = "test-user"
        today = date.today()

        mock_redis.hgetall.return_value = {}

        usage = await cost_tracker.get_daily_usage(user_id, today)

        assert usage.input_tokens == 0
        assert usage.output_tokens == 0
        assert usage.total_tokens == 0
        assert usage.estimated_cost == 0.0

    @pytest.mark.asyncio
    async def test_get_usage_history_returns_list(self, cost_tracker, mock_redis):
        """Test getting usage history returns list of daily usage."""
        user_id = "test-user"
        from datetime import date, timedelta

        # Use recent dates (within 30 days)
        recent_date_1 = (date.today() - timedelta(days=5)).isoformat()
        recent_date_2 = (date.today() - timedelta(days=10)).isoformat()

        # Mock Redis to return multiple days of data
        mock_redis.smembers = AsyncMock(return_value={
            recent_date_1.encode(),
            recent_date_2.encode(),
        })
        mock_redis.hgetall.side_effect = [
            {"input_tokens": "1000", "output_tokens": "500", "total_tokens": "1500", "estimated_cost": "0.002", "request_count": "3"},
            {"input_tokens": "2000", "output_tokens": "1000", "total_tokens": "3000", "estimated_cost": "0.004", "request_count": "5"},
        ]

        history = await cost_tracker.get_usage_history(user_id, days=30)

        assert len(history) == 2
        assert all(hasattr(day, "date") for day in history)
        assert all(hasattr(day, "usage") for day in history)

    @pytest.mark.asyncio
    async def test_estimate_cost_calculates_correctly(self, cost_tracker):
        """Test cost estimation based on token counts."""
        input_tokens = 1000
        output_tokens = 500
        # Default costs: $0.001 per 1k input, $0.002 per 1k output
        expected_cost = (1000 / 1000) * 0.001 + (500 / 1000) * 0.002

        cost = cost_tracker.estimate_cost(input_tokens, output_tokens)

        assert abs(cost - expected_cost) < 0.0001

    @pytest.mark.asyncio
    async def test_reset_daily_usage(self, cost_tracker, mock_redis):
        """Test resetting daily usage for a user."""
        user_id = "test-user"
        today = date.today()

        mock_redis.exists.return_value = 1

        await cost_tracker.reset_daily_usage(user_id, today)

        # Verify Redis delete was called
        assert mock_redis.delete.called


class TestQuotaManager:
    """Tests for quota enforcement."""

    @pytest.fixture
    def mock_redis(self):
        """Mock Redis client."""
        client = AsyncMock()
        client.get = AsyncMock(return_value=None)
        client.set = AsyncMock(return_value=True)
        client.incr = AsyncMock(return_value=1)
        client.expire = AsyncMock(return_value=True)
        client.ttl = AsyncMock(return_value=86400)  # 24 hours
        client.incrby = AsyncMock(return_value=1)
        client.exists = AsyncMock(return_value=0)
        client.delete = AsyncMock(return_value=True)
        return client

    @pytest.fixture
    def quota_manager(self, mock_redis):
        """Create a QuotaManager instance with mocked Redis."""
        qm = QuotaManager(daily_token_limit=100000)
        qm._redis_client = mock_redis
        return qm

    @pytest.mark.asyncio
    async def test_check_quota_allows_within_limit(self, quota_manager, mock_redis):
        """Test that quota check passes when usage is within limit."""
        user_id = "test-user"

        # Mock current usage well below limit
        mock_redis.get.return_value = "10000"  # 10k tokens used

        result = await quota_manager.check_quota(user_id)

        assert result.exceeded is False
        assert result.limit == 100000
        assert result.used == 10000
        assert result.remaining == 90000

    @pytest.mark.asyncio
    async def test_check_quota_blocks_when_exceeded(self, quota_manager, mock_redis):
        """Test that quota check fails when usage exceeds limit."""
        user_id = "test-user"

        # Mock current usage above limit
        mock_redis.get.return_value = "150000"  # 150k tokens used (limit is 100k)

        result = await quota_manager.check_quota(user_id)

        assert result.exceeded is True
        assert result.used == 150000
        assert result.remaining == 0

    @pytest.mark.asyncio
    async def test_consume_quota_increments_usage(self, quota_manager, mock_redis):
        """Test that consuming quota increments the usage counter."""
        user_id = "test-user"
        tokens = 5000

        # Mock current usage
        mock_redis.get.return_value = "10000"
        mock_redis.incrby.return_value = 15000

        await quota_manager.consume_quota(user_id, tokens)

        # Verify incrby was called
        assert mock_redis.incrby.called

    @pytest.mark.asyncio
    async def test_consume_quota_raises_when_exceeded(self, quota_manager, mock_redis):
        """Test that consuming quota raises error when limit exceeded."""
        user_id = "test-user"
        tokens = 50000

        # Mock current usage already near limit
        mock_redis.get.return_value = "90000"
        # After increment would be 140000 > 100000

        with pytest.raises(QuotaExceededError):
            await quota_manager.consume_quota(user_id, tokens)

    @pytest.mark.asyncio
    async def test_get_quota_status_returns_headers(self, quota_manager, mock_redis):
        """Test that quota status returns rate limit headers."""
        user_id = "test-user"
        mock_redis.get.return_value = "25000"
        mock_redis.ttl.return_value = 43200  # 12 hours

        status = await quota_manager.get_quota_status(user_id)

        assert "limit" in status
        assert "remaining" in status
        assert "reset_at" in status
        assert "retry_after" in status
        assert status["limit"] == 100000
        assert status["remaining"] == 75000

    @pytest.mark.asyncio
    async def test_quota_middleware_returns_429_on_exceeded(self, quota_manager, mock_redis):
        """Test that quota middleware would return 429 when quota exceeded."""
        user_id = "test-user"
        mock_redis.get.return_value = "150000"  # Exceeded

        # This simulates what the middleware would do
        result = await quota_manager.check_quota(user_id)

        assert result.exceeded is True
        # In actual middleware, this would raise HTTPException(429)
        # with headers: X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset


class TestQuotaIntegration:
    """Integration tests for quota (require Redis)."""

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_full_quota_flow_with_real_redis(self):
        """Full integration test with real Redis."""
        pytest.skip("Integration test requires running Redis")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
