"""Human-in-the-loop Approval API Endpoints."""

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

router = APIRouter(prefix="/approvals", tags=["approval"])


class ActionType(StrEnum):
    """Types of actions requiring approval."""

    DELETE_DOCUMENT = "delete_document"
    BULK_DELETE = "bulk_delete"
    EXPORT_DATA = "export_data"
    ADMIN_ACTION = "admin_action"


class ApprovalStatus(StrEnum):
    """Approval status."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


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


class ApprovalDecision(BaseModel):
    """Approval decision model."""

    approved: bool
    decided_by: str
    reason: str | None = None


@router.post("", response_model=ApprovalResponse, status_code=status.HTTP_201_CREATED)
async def create_approval(request: ApprovalRequest) -> ApprovalResponse:
    """Create a new approval request for a state-changing action."""
    # TODO: Implement actual approval storage
    from uuid import uuid4

    now = datetime.utcnow()

    return ApprovalResponse(
        id=uuid4(),
        action_type=request.action_type,
        resource_id=request.resource_id,
        resource_type=request.resource_type,
        reason=request.reason,
        requested_by=request.requested_by,
        status=ApprovalStatus.PENDING,
        metadata=request.metadata,
        created_at=now,
        updated_at=now,
    )


@router.get("", response_model=list[ApprovalResponse])
async def list_approvals(
    status: ApprovalStatus | None = None,
    requested_by: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[ApprovalResponse]:
    """List approval requests with optional filters."""
    # TODO: Implement actual approval listing
    return []


@router.get("/pending", response_model=list[ApprovalResponse])
async def list_pending_approvals(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[ApprovalResponse]:
    """List all pending approval requests."""
    # TODO: Implement actual pending approval listing
    return []


@router.get("/{approval_id}", response_model=ApprovalResponse)
async def get_approval(approval_id: UUID) -> ApprovalResponse:
    """Get a specific approval request."""
    # TODO: Implement actual approval retrieval
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Approval not found",
    )


@router.post("/{approval_id}/decide", response_model=ApprovalResponse)
async def decide_approval(approval_id: UUID, decision: ApprovalDecision) -> ApprovalResponse:
    """Approve or reject a pending approval request."""
    # TODO: Implement actual approval decision
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Approval decision not yet implemented",
    )


@router.post("/{approval_id}/execute", status_code=status.HTTP_200_OK)
async def execute_approved_action(approval_id: UUID) -> dict:
    """Execute an approved action."""
    # TODO: Implement actual action execution
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Action execution not yet implemented",
    )
