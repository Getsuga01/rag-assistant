"""Evaluation API Endpoints."""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from rag_assistant.core.config import settings
from rag_assistant.eval.evaluator import EvaluationReport as EvaluatorReport
from rag_assistant.eval.evaluator import Evaluator
from rag_assistant.eval.golden_set import GoldenSet, GoldenSetItem, get_default_golden_set

router = APIRouter(prefix="/eval", tags=["eval"])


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


class EvaluationRequest(BaseModel):
    """Evaluation run request model."""

    golden_set_path: str | None = None
    user_id: str = "eval-user"
    filters: dict = Field(default_factory=dict)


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
    # Load golden set
    if request.golden_set_path:
        golden_set = GoldenSet.load(request.golden_set_path)
    else:
        golden_set = get_default_golden_set()

    if len(golden_set) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Golden set is empty. Provide a valid golden_set_path or configure default.",
        )

    # Run evaluation
    evaluator = Evaluator(
        source_recall_threshold=settings.eval_source_recall_threshold,
        answer_correctness_threshold=settings.eval_answer_correctness_threshold,
    )
    report = await evaluator.run(golden_set, request.user_id, request.filters)

    # Convert to API response model
    return _convert_report(report)


@router.get("/golden-set", response_model=list[GoldenSetItem])
async def get_golden_set() -> list[GoldenSetItem]:
    """Get the current golden set."""
    golden_set = get_default_golden_set()
    return golden_set.items


@router.post("/golden-set", response_model=list[GoldenSetItem])
async def update_golden_set(items: list[GoldenSetItem]) -> list[GoldenSetItem]:
    """Update the golden set."""
    # For now, save to default path
    golden_set = GoldenSet(items=items)
    golden_set.save(settings.eval_golden_set_path)
    return items


@router.get("/history", response_model=list[EvaluationReport])
async def get_evaluation_history(
    limit: int = 10,
    offset: int = 0,
) -> list[EvaluationReport]:
    """Get evaluation run history."""
    # TODO: Implement actual history retrieval from persistent storage
    return []


def _convert_report(report: EvaluatorReport) -> EvaluationReport:
    """Convert internal evaluator report to API response model."""
    return EvaluationReport(
        run_id=report.run_id,
        started_at=report.started_at,
        completed_at=report.completed_at,
        total_items=report.total_items,
        passed_items=report.passed_items,
        failed_items=report.failed_items,
        overall_source_recall=report.overall_source_recall,
        overall_answer_correctness=report.overall_answer_correctness,
        average_cost=report.average_cost,
        average_latency_ms=report.average_latency_ms,
        item_results=[
            EvaluationItemResult(
                item_id=r.item_id,
                question=r.question,
                generated_answer=r.generated_answer,
                expected_answer=r.expected_answer,
                retrieved_sources=r.retrieved_sources,
                expected_sources=r.expected_sources,
                source_recall=SourceRecallMetrics(
                    recall=r.source_recall.recall,
                    precision=r.source_recall.precision,
                    f1=r.source_recall.f1,
                    total_expected=r.source_recall.total_expected,
                    total_retrieved=r.source_recall.total_retrieved,
                    matched=r.source_recall.matched,
                ),
                answer_correctness=AnswerCorrectnessMetrics(
                    score=r.answer_correctness.score,
                    method=r.answer_correctness.method,
                    details=r.answer_correctness.details,
                ),
                cost=r.cost,
                latency_ms=r.latency_ms,
                passed=r.passed,
            )
            for r in report.item_results
        ],
        threshold_source_recall=report.threshold_source_recall,
        threshold_answer_correctness=report.threshold_answer_correctness,
        regression_detected=report.regression_detected,
    )
