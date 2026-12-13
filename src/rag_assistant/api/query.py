"""Query API Endpoints - RAG Query Pipeline."""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from rag_assistant.core.config import settings

router = APIRouter(prefix="/query", tags=["query"])


class QueryRequest(BaseModel):
    """Request model for RAG query."""

    question: str = Field(..., min_length=1, max_length=2000, description="User question")
    user_id: str = Field(..., description="User identifier for cost tracking")
    top_k: int | None = Field(default=None, ge=1, le=20, description="Number of chunks to retrieve")
    include_citations: bool = True


class Citation(BaseModel):
    """Citation model for source references."""

    document_id: str
    chunk_id: str
    content: str
    score: float


class QueryResponse(BaseModel):
    """Response model for RAG query."""

    answer: str
    citations: list[Citation] = []
    cost_estimate: float = 0.0
    tokens_used: int = 0
    guardrail_verdict: str = "passed"


class GuardrailVerdict(BaseModel):
    """Guardrail verdict model."""

    blocked: bool
    reasons: list[str] = []


@router.post("", response_model=QueryResponse, status_code=status.HTTP_200_OK)
async def query_rag(request: QueryRequest) -> QueryResponse:
    """
    Process a RAG query with guardrails.

    This endpoint orchestrates:
    1. Input guardrail scan (prompt injection, PII)
    2. Vector similarity search + reranking
    3. LLM generation with citations
    4. Output guardrail scan (PII redaction, citation validation)
    5. Cost tracking
    """
    # TODO: Implement full RAG pipeline
    # For now, return a mock response

    if settings.mock_llm_enabled:
        return QueryResponse(
            answer=settings.mock_llm_response,
            citations=[],
            cost_estimate=0.0,
            tokens_used=0,
            guardrail_verdict="passed",
        )

    # Placeholder for actual implementation
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="RAG query pipeline not yet implemented",
    )


@router.post("/guardrails/scan-input", response_model=GuardrailVerdict)
async def scan_input(text: str) -> GuardrailVerdict:
    """Scan user input for prompt injection and PII."""
    # TODO: Implement input guardrails
    return GuardrailVerdict(blocked=False, reasons=[])


@router.post("/guardrails/scan-output", response_model=GuardrailVerdict)
async def scan_output(text: str, citations: list[Citation]) -> GuardrailVerdict:
    """Scan LLM output for PII and citation validity."""
    # TODO: Implement output guardrails
    return GuardrailVerdict(blocked=False, reasons=[])
