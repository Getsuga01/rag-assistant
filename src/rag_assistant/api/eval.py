"""Evaluation API Endpoints."""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from rag_assistant.core.config import settings

router = APIRouter(prefix="/eval", tags=["eval"])


class GoldenSetItem(BaseModel):
    """Golden set item model."""

    id: str
    question: str
    expected_answer: str
    expected_sources: list[str] = []
    category: str | None = None
    difficulty: str | None = None


class EvaluationRequest(BaseModel):
    """Evaluation run request model."""

    golden_set_path: str | None = None
    user_id: str = "eval-user"
    filters: dict = Field(default_factory=dict)


class SourceRecallMetrics(BaseModel):
    """Source recall metrics."""

    recall: float
    precision: float
    f1: float
    total_expected: int
    total_retrieved: int
    matched: int


class AnswerCorrectnessMetrics(BaseModel):
    """Answer correctness metrics."""

    score: float
    method: str  # exact_match, llm_judge, semantic_similarity
    details: dict = Field(default_factory=dict)


class EvaluationItemResult(BaseModel):
    """Individual evaluation item result."""

    item_id: str
    question: str
    generated_answer: str
    expected_answer: str
    retrieved_sources: list[str]
    expected_sources: list[str]
    source_recall: SourceRecallMetrics
    answer_correctness: AnswerCorrectnessMetrics
    cost: float
    latency_ms: int
    passed: bool


class EvaluationReport(BaseModel):
    """Evaluation report model."""

    run_id: UUID
    started_at: datetime
    completed_at: datetime
    total_items: int
    passed_items: int
    failed_items: int
    overall_source_recall: float
    overall_answer_correctness: float
    average_cost: float
    average_latency_ms: float
    item_results: list[EvaluationItemResult]
    threshold_source_recall: float
    threshold_answer_correctness: float
    regression_detected: bool


@router.post("/run", response_model=EvaluationReport, status_code=status.HTTP_202_ACCEPTED)
async def run_evaluation(request: EvaluationRequest) -> EvaluationReport:
    """
    Run evaluation against golden set.

    This endpoint:
    1. Loads golden set from file or default path
    2. Runs query pipeline for each question
    3. Compares retrieved sources vs expected (source recall)
    4. Compares generated answer vs expected (answer correctness)
    5. Produces report with pass/fail per item and overall
    6. Fails CI if below threshold
    """
    # TODO: Implement actual evaluation runner
    from uuid import uuid4

    now = datetime.utcnow()

    return EvaluationReport(
        run_id=uuid4(),
        started_at=now,
        completed_at=now,
        total_items=0,
        passed_items=0,
        failed_items=0,
        overall_source_recall=0.0,
        overall_answer_correctness=0.0,
        average_cost=0.0,
        average_latency_ms=0.0,
        item_results=[],
        threshold_source_recall=settings.eval_source_recall_threshold,
        threshold_answer_correctness=settings.eval_answer_correctness_threshold,
        regression_detected=False,
    )


@router.get("/golden-set", response_model=list[GoldenSetItem])
async def get_golden_set() -> list[GoldenSetItem]:
    """Get the current golden set."""
    # TODO: Implement actual golden set loading
    return []


@router.post("/golden-set", response_model=list[GoldenSetItem])
async def update_golden_set(items: list[GoldenSetItem]) -> list[GoldenSetItem]:
    """Update the golden set."""
    # TODO: Implement actual golden set update
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Golden set update not yet implemented",
    )


@router.get("/history", response_model=list[EvaluationReport])
async def get_evaluation_history(
    limit: int = 10,
    offset: int = 0,
) -> list[EvaluationReport]:
    """Get evaluation run history."""
    # TODO: Implement actual history retrieval
    return []
