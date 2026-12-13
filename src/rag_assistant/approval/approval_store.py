"""Approval Store - Human-in-the-loop approval for state-changing actions."""

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

from rag_assistant.db.redis import get_redis_client

logger = logging.getLogger(__name__)


class ActionType(StrEnum):
    """Types of actions requiring approval."""

    DELETE_DOCUMENT = "delete_document"
    BULK_DELETE = "bulk_delete"
    EXPORT_DATA = "export_data"
    ADMIN_ACTION = "admin_action"
    MODIFY_CONFIG = "modify_config"


class ApprovalStatus(StrEnum):
    """Approval status."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    EXECUTED = "executed"


@dataclass
class Approval:
    """Approval request for a state-changing action."""

    id: uuid.UUID
    action_type: ActionType
    resource_id: str
    resource_type: str
    reason: str
    requested_by: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    approved_by: str | None = None
    approved_at: datetime | None = None
    rejection_reason: str | None = None
    executed_at: datetime | None = None
    expires_at: datetime | None = None

    def is_expired(self) -> bool:
        """Check if approval has expired."""
        return self.expires_at is not None and datetime.utcnow() > self.expires_at

    def can_execute(self) -> bool:
        """Check if approval can be executed."""
        return self.status == ApprovalStatus.APPROVED and not self.is_expired()

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "id": str(self.id),
            "action_type": self.action_type.value,
            "resource_id": self.resource_id,
            "resource_type": self.resource_type,
            "reason": self.reason,
            "requested_by": self.requested_by,
            "status": self.status.value,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "approved_by": self.approved_by or "",
            "approved_at": self.approved_at.isoformat() if self.approved_at else "",
            "rejection_reason": self.rejection_reason or "",
            "executed_at": self.executed_at.isoformat() if self.executed_at else "",
            "expires_at": self.expires_at.isoformat() if self.expires_at else "",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Approval":
        """Create Approval from dictionary."""
        return cls(
            id=uuid.UUID(data["id"]),
            action_type=ActionType(data["action_type"]),
            resource_id=data["resource_id"],
            resource_type=data["resource_type"],
            reason=data["reason"],
            requested_by=data["requested_by"],
            status=ApprovalStatus(data["status"]),
            metadata=data.get("metadata", {}),
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            approved_by=data.get("approved_by") or None,
            approved_at=datetime.fromisoformat(data["approved_at"]) if data.get("approved_at") else None,
            rejection_reason=data.get("rejection_reason") or None,
            executed_at=datetime.fromisoformat(data["executed_at"]) if data.get("executed_at") else None,
            expires_at=datetime.fromisoformat(data["expires_at"]) if data.get("expires_at") else None,
        )


class ApprovalStore:
    """Stores and manages approval requests using Redis."""

    # Redis key prefixes
    APPROVAL_KEY_PREFIX = "approval"
    APPROVAL_INDEX_PREFIX = "approvals"  # For indexing by status, user, etc.

    # Default expiration for pending approvals (24 hours)
    DEFAULT_EXPIRY_HOURS = 24

    def __init__(self, default_expiry_hours: int | None = None) -> None:
        """
        Initialize the approval store.

        Args:
            default_expiry_hours: Hours until pending approval expires (default 24).
        """
        self.default_expiry_hours = default_expiry_hours or self.DEFAULT_EXPIRY_HOURS

        logger.info("Initialized ApprovalStore with default expiry: %d hours", self.default_expiry_hours)

    def _get_approval_key(self, approval_id: uuid.UUID) -> str:
        """Generate Redis key for an approval."""
        return f"{self.APPROVAL_KEY_PREFIX}:{approval_id}"

    def _get_user_approvals_key(self, user_id: str) -> str:
        """Generate Redis key for user's approvals (set of approval IDs)."""
        return f"{self.APPROVAL_INDEX_PREFIX}:user:{user_id}"

    def _get_status_approvals_key(self, status: ApprovalStatus) -> str:
        """Generate Redis key for approvals by status (set of approval IDs)."""
        return f"{self.APPROVAL_INDEX_PREFIX}:status:{status.value}"

    def _get_resource_approvals_key(self, resource_type: str, resource_id: str) -> str:
        """Generate Redis key for approvals by resource."""
        return f"{self.APPROVAL_INDEX_PREFIX}:resource:{resource_type}:{resource_id}"

    async def create_approval(
        self,
        action_type: ActionType,
        resource_id: str,
        resource_type: str,
        reason: str,
        requested_by: str,
        metadata: dict[str, Any] | None = None,
        expiry_hours: int | None = None,
    ) -> Approval:
        """
        Create a new approval request.

        Args:
            action_type: Type of action requiring approval.
            resource_id: ID of the resource being acted upon.
            resource_type: Type of resource (e.g., "document", "config").
            reason: Reason for the action.
            requested_by: User ID requesting the action.
            metadata: Additional metadata.
            expiry_hours: Hours until approval expires (default from settings).

        Returns:
            Created Approval object.
        """
        approval_id = uuid.uuid4()
        now = datetime.utcnow()
        expiry = expiry_hours or self.default_expiry_hours
        expires_at = now + timedelta(hours=expiry)

        approval = Approval(
            id=approval_id,
            action_type=action_type,
            resource_id=resource_id,
            resource_type=resource_type,
            reason=reason,
            requested_by=requested_by,
            status=ApprovalStatus.PENDING,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
            expires_at=expires_at,
        )

        redis = await get_redis_client()

        # Store approval
        await redis.hset(self._get_approval_key(approval_id), mapping=approval.to_dict())

        # Set expiry on the approval key
        await redis.expire(self._get_approval_key(approval_id), expiry * 3600 + 3600)

        # Index by user
        await redis.sadd(self._get_user_approvals_key(requested_by), str(approval_id))

        # Index by status
        await redis.sadd(self._get_status_approvals_key(ApprovalStatus.PENDING), str(approval_id))

        # Index by resource
        await redis.sadd(self._get_resource_approvals_key(resource_type, resource_id), str(approval_id))

        logger.info(
            "Created approval %s for %s %s by %s",
            approval_id,
            action_type.value,
            resource_id,
            requested_by,
        )

        return approval

    async def get_approval(self, approval_id: uuid.UUID) -> Approval | None:
        """
        Get an approval by ID.

        Args:
            approval_id: Approval UUID.

        Returns:
            Approval object or None if not found.
        """
        redis = await get_redis_client()
        data = await redis.hgetall(self._get_approval_key(approval_id))

        if not data:
            return None

        return Approval.from_dict(data)

    async def list_approvals(
        self,
        status: ApprovalStatus | None = None,
        requested_by: str | None = None,
        resource_type: str | None = None,
        resource_id: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[Approval]:
        """
        List approvals with optional filters.

        Args:
            status: Filter by status.
            requested_by: Filter by requesting user.
            resource_type: Filter by resource type.
            resource_id: Filter by resource ID.
            limit: Maximum number of results.
            offset: Offset for pagination.

        Returns:
            List of Approval objects.
        """
        redis = await get_redis_client()

        # Determine which index to use
        if status:
            index_key = self._get_status_approvals_key(status)
        elif requested_by:
            index_key = self._get_user_approvals_key(requested_by)
        elif resource_type and resource_id:
            index_key = self._get_resource_approvals_key(resource_type, resource_id)
        else:
            # No index available, would need to scan all keys (not implemented)
            logger.warning("Listing approvals without filter requires full scan, not implemented")
            return []

        # Get approval IDs from index
        approval_ids = await redis.zrange(index_key, offset, offset + limit - 1) if False else await redis.smembers(index_key)

        # Fetch approvals
        approvals = []
        for aid_bytes in approval_ids:
            aid = uuid.UUID(aid_bytes.decode() if isinstance(aid_bytes, bytes) else aid_bytes)
            approval = await self.get_approval(aid)
            if approval:
                # Apply additional filters
                if requested_by and approval.requested_by != requested_by:
                    continue
                if resource_type and approval.resource_type != resource_type:
                    continue
                if resource_id and approval.resource_id != resource_id:
                    continue
                approvals.append(approval)

        # Sort by created_at descending
        approvals.sort(key=lambda a: a.created_at, reverse=True)

        return approvals[:limit]

    async def list_pending_approvals(
        self,
        limit: int = 20,
        offset: int = 0,
    ) -> list[Approval]:
        """
        List all pending approval requests.

        Args:
            limit: Maximum number of results.
            offset: Offset for pagination.

        Returns:
            List of pending Approval objects.
        """
        return await self.list_approvals(status=ApprovalStatus.PENDING, limit=limit, offset=offset)

    async def decide_approval(
        self,
        approval_id: uuid.UUID,
        approved: bool,
        decided_by: str,
        reason: str | None = None,
    ) -> Approval | None:
        """
        Approve or reject a pending approval request.

        Args:
            approval_id: Approval UUID.
            approved: True to approve, False to reject.
            decided_by: User ID making the decision.
            reason: Optional reason for decision.

        Returns:
            Updated Approval object or None if not found.
        """
        approval = await self.get_approval(approval_id)

        if not approval:
            logger.warning("Approval %s not found for decision", approval_id)
            return None

        if approval.status != ApprovalStatus.PENDING:
            logger.warning("Approval %s is not pending (status: %s)", approval_id, approval.status)
            return None

        if approval.is_expired():
            approval.status = ApprovalStatus.EXPIRED
            await self._save_approval(approval)
            logger.warning("Approval %s has expired", approval_id)
            return approval

        now = datetime.utcnow()
        approval.updated_at = now

        if approved:
            approval.status = ApprovalStatus.APPROVED
            approval.approved_by = decided_by
            approval.approved_at = now
            logger.info("Approval %s approved by %s", approval_id, decided_by)
        else:
            approval.status = ApprovalStatus.REJECTED
            approval.rejection_reason = reason or "Rejected by admin"
            logger.info("Approval %s rejected by %s: %s", approval_id, decided_by, reason)

        await self._save_approval(approval)
        await self._update_status_index(approval)

        return approval

    async def execute_approval(self, approval_id: uuid.UUID) -> Approval | None:
        """
        Mark an approval as executed.

        Args:
            approval_id: Approval UUID.

        Returns:
            Updated Approval object or None if not found/cannot execute.
        """
        approval = await self.get_approval(approval_id)

        if not approval:
            logger.warning("Approval %s not found for execution", approval_id)
            return None

        if not approval.can_execute():
            logger.warning("Approval %s cannot be executed (status: %s, expired: %s)",
                          approval_id, approval.status, approval.is_expired())
            return None

        now = datetime.utcnow()
        approval.status = ApprovalStatus.EXECUTED
        approval.executed_at = now
        approval.updated_at = now

        await self._save_approval(approval)
        await self._update_status_index(approval)

        logger.info("Approval %s executed", approval_id)
        return approval

    async def _save_approval(self, approval: Approval) -> None:
        """Save approval to Redis."""
        redis = await get_redis_client()
        await redis.hset(self._get_approval_key(approval.id), mapping=approval.to_dict())

    async def _update_status_index(self, approval: Approval) -> None:
        """Update status index for an approval."""
        redis = await get_redis_client()

        # Remove from old status indices (all possible statuses)
        for status in ApprovalStatus:
            await redis.srem(self._get_status_approvals_key(status), str(approval.id))

        # Add to new status index
        await redis.sadd(self._get_status_approvals_key(approval.status), str(approval.id))

    async def cleanup_expired(self) -> int:
        """
        Clean up expired pending approvals.

        Returns:
            Number of approvals marked as expired.
        """
        redis = await get_redis_client()

        # Get all pending approval IDs
        pending_ids = await redis.smembers(self._get_status_approvals_key(ApprovalStatus.PENDING))

        expired_count = 0
        for aid_bytes in pending_ids:
            aid = uuid.UUID(aid_bytes.decode() if isinstance(aid_bytes, bytes) else aid_bytes)
            approval = await self.get_approval(aid)

            if approval and approval.is_expired():
                approval.status = ApprovalStatus.EXPIRED
                approval.updated_at = datetime.utcnow()
                await self._save_approval(approval)
                await self._update_status_index(approval)
                expired_count += 1
                logger.info("Marked approval %s as expired", aid)

        return expired_count


# Global instance
_approval_store: ApprovalStore | None = None


def get_approval_store() -> ApprovalStore:
    """Get or create the global approval store instance."""
    global _approval_store
    if _approval_store is None:
        _approval_store = ApprovalStore()
    return _approval_store


def reset_approval_store() -> None:
    """Reset the global approval store (for testing)."""
    global _approval_store
    _approval_store = None
