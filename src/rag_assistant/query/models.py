"""Shared models for query package."""

from typing import Any

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Citation model for source references."""

    document_id: str
    chunk_id: str
    content: str
    score: float


class GuardrailVerdict(BaseModel):
    """Guardrail verdict model."""

    blocked: bool
    reasons: list[str] = Field(default_factory=list)
    redacted_text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    """Request model for RAG query."""

    question: str = Field(..., min_length=1, max_length=2000, description="User question")
    user_id: str = Field(..., description="User identifier for cost tracking")
    top_k: int | None = Field(default=None, ge=1, le=20, description="Number of chunks to retrieve")
    include_citations: bool = True
    filter_tags: list[str] | None = None


class QueryResponse(BaseModel):
    """Response model for RAG query."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    cost_estimate: float = 0.0
    tokens_used: int = 0
    guardrail_verdict: str = "passed"


class ScanInputRequest(BaseModel):
    """Request model for input scan."""

    text: str


class ScanOutputRequest(BaseModel):
    """Request model for output scan."""

    text: str
    citations: list[Citation] = Field(default_factory=list)
