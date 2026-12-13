"""Billing and Cost Tracking API Endpoints."""

from datetime import date

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from rag_assistant.core.config import settings

router = APIRouter(prefix="/billing", tags=["billing"])


class TokenUsage(BaseModel):
    """Token usage model."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float = 0.0


class DailyUsage(BaseModel):
    """Daily usage model."""

    date: date
    usage: TokenUsage
    request_count: int = 0


class UserBillingResponse(BaseModel):
    """User billing response model."""

    user_id: str
    daily_limit: int
    current_usage: TokenUsage
    remaining_tokens: int
    usage_history: list[DailyUsage] = []


class CostEstimateRequest(BaseModel):
    """Cost estimate request model."""

    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)


class CostEstimateResponse(BaseModel):
    """Cost estimate response model."""

    input_cost: float
    output_cost: float
    total_cost: float


@router.get("/{user_id}", response_model=UserBillingResponse)
async def get_user_billing(
    user_id: str,
    days: int = Query(default=30, ge=1, le=365),
) -> UserBillingResponse:
    """Get billing information for a user."""
    # TODO: Implement actual billing retrieval from Redis/Postgres
    return UserBillingResponse(
        user_id=user_id,
        daily_limit=settings.daily_token_limit_per_user,
        current_usage=TokenUsage(),
        remaining_tokens=settings.daily_token_limit_per_user,
        usage_history=[],
    )


@router.post("/estimate", response_model=CostEstimateResponse)
async def estimate_cost(request: CostEstimateRequest) -> CostEstimateResponse:
    """Estimate cost for a given token usage."""
    input_cost = (request.input_tokens / 1000) * settings.cost_per_1k_input_tokens
    output_cost = (request.output_tokens / 1000) * settings.cost_per_1k_output_tokens

    return CostEstimateResponse(
        input_cost=round(input_cost, 6),
        output_cost=round(output_cost, 6),
        total_cost=round(input_cost + output_cost, 6),
    )


@router.get("/{user_id}/quota", response_model=dict)
async def check_quota(user_id: str) -> dict:
    """Check if user has exceeded their daily quota."""
    # TODO: Implement actual quota check
    return {
        "user_id": user_id,
        "limit": settings.daily_token_limit_per_user,
        "used": 0,
        "remaining": settings.daily_token_limit_per_user,
        "exceeded": False,
        "reset_at": "2024-01-01T00:00:00Z",
    }
