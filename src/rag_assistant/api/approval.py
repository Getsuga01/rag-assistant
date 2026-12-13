"""Human-in-the-loop Approval API Endpoints."""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from rag_assistant.approval.approval_store import (
    ActionType,
    Approval,
    ApprovalStatus,
    get_approval_store,
)

router = APIRouter(prefix="/approvals", tags=["approval"])


class ApprovalRequest(BaseModel):
    """Request model for creating an approval."""

    action_type: ActionType
    resource_id: str
    resource_type: str
    reason: str = Field(..., min_length=1, max_length=1000)
    requested_by: str
    metadata: dict = Field(default_factory=dict)


class ApprovalResponse(BaseModel):
    """Approval response model."""

    id: UUID
    action_type: ActionType
    resource_id: str
    resource_type: str
    reason: str
    requested_by: str
    status: ApprovalStatus
    metadata: dict
    created_at: datetime
    updated_at: datetime
    approved_by: str | None = None
    approved_at: datetime | None = None
    rejection_reason: str | None = None
    executed_at: datetime | None = None
    expires_at: datetime | None = None


class ApprovalDecision(BaseModel):
    """Approval decision model."""

    approved: bool
    decided_by: str
    reason: str | None = None


def _to_response(approval: Approval) -> ApprovalResponse:
    """Convert internal Approval to API response model."""
    return ApprovalResponse(
        id=approval.id,
        action_type=approval.action_type,
        resource_id=approval.resource_id,
        resource_type=approval.resource_type,
        reason=approval.reason,
        requested_by=approval.requested_by,
        status=approval.status,
        metadata=approval.metadata,
        created_at=approval.created_at,
        updated_at=approval.updated_at,
        approved_by=approval.approved_by,
        approved_at=approval.approved_at,
        rejection_reason=approval.rejection_reason,
        executed_at=approval.executed_at,
        expires_at=approval.expires_at,
    )


@router.post("", response_model=ApprovalResponse, status_code=status.HTTP_201_CREATED)
async def create_approval(request: ApprovalRequest) -> ApprovalResponse:
    """Create a new approval request for a state-changing action."""
    approval_store = get_approval_store()

    approval = await approval_store.create_approval(
        action_type=request.action_type,
        resource_id=request.resource_id,
        resource_type=request.resource_type,
        reason=request.reason,
        requested_by=request.requested_by,
        metadata=request.metadata,
    )

    return _to_response(approval)


@router.get("", response_model=list[ApprovalResponse])
async def list_approvals(
    status: ApprovalStatus | None = None,
    requested_by: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[ApprovalResponse]:
    """List approval requests with optional filters."""
    approval_store = get_approval_store()

    approvals = await approval_store.list_approvals(
        status=status,
        requested_by=requested_by,
        limit=limit,
        offset=offset,
    )

    return [_to_response(a) for a in approvals]


@router.get("/pending", response_model=list[ApprovalResponse])
async def list_pending_approvals(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[ApprovalResponse]:
    """List all pending approval requests."""
    approval_store = get_approval_store()

    approvals = await approval_store.list_pending_approvals(limit=limit, offset=offset)

    return [_to_response(a) for a in approvals]


@router.get("/{approval_id}", response_model=ApprovalResponse)
async def get_approval(approval_id: UUID) -> ApprovalResponse:
    """Get a specific approval request."""
    approval_store = get_approval_store()

    approval = await approval_store.get_approval(approval_id)

    if not approval:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approval not found",
        )

    return _to_response(approval)


@router.post("/{approval_id}/decide", response_model=ApprovalResponse)
async def decide_approval(approval_id: UUID, decision: ApprovalDecision) -> ApprovalResponse:
    """Approve or reject a pending approval request."""
    approval_store = get_approval_store()

    approval = await approval_store.decide_approval(
        approval_id=approval_id,
        approved=decision.approved,
        decided_by=decision.decided_by,
        reason=decision.reason,
    )

    if not approval:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approval not found or not in pending state",
        )

    return _to_response(approval)


@router.post("/{approval_id}/execute", status_code=status.HTTP_200_OK)
async def execute_approved_action(approval_id: UUID) -> dict:
    """Execute an approved action."""
    approval_store = get_approval_store()

    approval = await approval_store.execute_approval(approval_id)

    if not approval:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Approval not found, not approved, or expired",
        )

    # TODO: Actually execute the action based on approval.action_type
    # For now, just return success
    return {
        "success": True,
        "approval_id": str(approval_id),
        "action_type": approval.action_type.value,
        "resource_id": approval.resource_id,
        "resource_type": approval.resource_type,
        "executed_at": approval.executed_at.isoformat() if approval.executed_at else None,
    }
