"""Billing and Cost Tracking API Endpoints."""

from datetime import date

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from rag_assistant.billing.cost_tracker import TokenUsage, get_cost_tracker
from rag_assistant.billing.quota import get_quota_manager
from rag_assistant.core.config import settings

router = APIRouter(prefix="/billing", tags=["billing"])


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
    cost_tracker = get_cost_tracker()
    quota_manager = get_quota_manager()

    # Get current daily usage
    current_usage = await cost_tracker.get_daily_usage(user_id)

    # Get quota status
    quota_status = await quota_manager.check_quota(user_id)

    # Get usage history
    history = await cost_tracker.get_usage_history(user_id, days=days)
    daily_usage_list = [
        DailyUsage(date=d.date, usage=d.usage, request_count=d.usage.request_count)
        for d in history
    ]

    return UserBillingResponse(
        user_id=user_id,
        daily_limit=settings.daily_token_limit_per_user,
        current_usage=current_usage,
        remaining_tokens=quota_status.remaining,
        usage_history=daily_usage_list,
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
    quota_manager = get_quota_manager()
    status = await quota_manager.get_quota_status(user_id)
    return status


@router.post("/{user_id}/quota/consume", response_model=dict)
async def consume_quota(user_id: str, tokens: int = Query(..., ge=1)) -> dict:
    """Manually consume quota for a user (for testing/admin)."""
    from fastapi import HTTPException
    from fastapi import status as http_status

    quota_manager = get_quota_manager()
    try:
        status = await quota_manager.consume_quota(user_id, tokens)
        return status.to_dict()
    except Exception as e:
        raise HTTPException(
            status_code=http_status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(e),
            headers=e.to_headers() if hasattr(e, "to_headers") else None,
        ) from e


@router.get("/{user_id}/summary", response_model=dict)
async def get_user_summary(user_id: str, days: int = Query(default=30, ge=1, le=365)) -> dict:
    """Get comprehensive billing summary for a user."""
    cost_tracker = get_cost_tracker()
    return await cost_tracker.get_user_summary(user_id, days)
