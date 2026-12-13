"""Query API Endpoints - RAG Query Pipeline."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from rag_assistant.query.guardrails import Guardrails
from rag_assistant.query.models import (
    GuardrailVerdict,
    QueryRequest,
    QueryResponse,
    ScanInputRequest,
    ScanOutputRequest,
)
from rag_assistant.query.router import QueryRouter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["query"])


# Dependency to get QueryRouter
async def get_query_router() -> QueryRouter:
    """Get QueryRouter instance."""
    return QueryRouter()


# Dependency to get Guardrails
async def get_guardrails() -> Guardrails:
    """Get Guardrails instance."""
    return Guardrails()


@router.post("", response_model=QueryResponse, status_code=status.HTTP_200_OK)
async def query_rag(
    request: QueryRequest,
    query_router: QueryRouter = Depends(get_query_router),
) -> QueryResponse:
    """
    Process a RAG query with guardrails.

    This endpoint orchestrates:
    1. Input guardrail scan (prompt injection, PII)
    2. Vector similarity search + reranking
    3. LLM generation with citations
    4. Output guardrail scan (PII redaction, citation validation)
    5. Cost tracking
    """
    try:
        response = await query_router.query_rag(
            question=request.question,
            user_id=request.user_id,
            top_k=request.top_k,
            filter_tags=request.filter_tags,
            include_citations=request.include_citations,
        )
        return response
    except Exception as e:
        logger.error("Query failed for user %s: %s", request.user_id, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing failed: {str(e)}",
        ) from e


@router.post("/guardrails/scan-input", response_model=GuardrailVerdict)
async def scan_input(
    request: ScanInputRequest,
    guardrails: Guardrails = Depends(get_guardrails),
) -> GuardrailVerdict:
    """Scan user input for prompt injection and PII."""
    verdict = guardrails.scan_input(request.text)
    return GuardrailVerdict(
        blocked=verdict.blocked,
        reasons=verdict.reasons,
        redacted_text=verdict.redacted_text,
    )


@router.post("/guardrails/scan-output", response_model=GuardrailVerdict)
async def scan_output(
    request: ScanOutputRequest,
    guardrails: Guardrails = Depends(get_guardrails),
) -> GuardrailVerdict:
    """Scan LLM output for PII and citation validity."""
    verdict = guardrails.scan_output(request.text, request.citations)
    return GuardrailVerdict(
        blocked=verdict.blocked,
        reasons=verdict.reasons,
        redacted_text=verdict.redacted_text,
    )
