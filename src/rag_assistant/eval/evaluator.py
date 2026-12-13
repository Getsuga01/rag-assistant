"""Evaluator for Golden-Set Evaluation - Compare retrieved sources and answer correctness."""

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from rag_assistant.core.config import settings
from rag_assistant.eval.golden_set import GoldenSet, GoldenSetItem
from rag_assistant.query.router import query_rag

logger = logging.getLogger(__name__)


@dataclass
class SourceRecallMetrics:
    """Metrics for source retrieval recall."""

    recall: float = 0.0
    precision: float = 0.0
    f1: float = 0.0
    total_expected: int = 0
    total_retrieved: int = 0
    matched: int = 0


@dataclass
class AnswerCorrectnessMetrics:
    """Metrics for answer correctness."""

    score: float = 0.0
    method: str = "semantic_similarity"  # exact_match, llm_judge, semantic_similarity
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationItemResult:
    """Result for a single evaluation item."""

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


@dataclass
class EvaluationReport:
    """Complete evaluation report."""

    run_id: uuid.UUID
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

    def to_dict(self) -> dict[str, Any]:
        """Convert report to dictionary for serialization."""
        return {
            "run_id": str(self.run_id),
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "total_items": self.total_items,
            "passed_items": self.passed_items,
            "failed_items": self.failed_items,
            "overall_source_recall": self.overall_source_recall,
            "overall_answer_correctness": self.overall_answer_correctness,
            "average_cost": self.average_cost,
            "average_latency_ms": self.average_latency_ms,
            "item_results": [
                {
                    "item_id": r.item_id,
                    "question": r.question,
                    "generated_answer": r.generated_answer,
                    "expected_answer": r.expected_answer,
                    "retrieved_sources": r.retrieved_sources,
                    "expected_sources": r.expected_sources,
                    "source_recall": {
                        "recall": r.source_recall.recall,
                        "precision": r.source_recall.precision,
                        "f1": r.source_recall.f1,
                        "total_expected": r.source_recall.total_expected,
                        "total_retrieved": r.source_recall.total_retrieved,
                        "matched": r.source_recall.matched,
                    },
                    "answer_correctness": {
                        "score": r.answer_correctness.score,
                        "method": r.answer_correctness.method,
                        "details": r.answer_correctness.details,
                    },
                    "cost": r.cost,
                    "latency_ms": r.latency_ms,
                    "passed": r.passed,
                }
                for r in self.item_results
            ],
            "threshold_source_recall": self.threshold_source_recall,
            "threshold_answer_correctness": self.threshold_answer_correctness,
            "regression_detected": self.regression_detected,
        }


class Evaluator:
    """Evaluates RAG system against a golden set."""

    def __init__(
        self,
        source_recall_threshold: float | None = None,
        answer_correctness_threshold: float | None = None,
    ) -> None:
        """
        Initialize the evaluator.

        Args:
            source_recall_threshold: Minimum source recall to pass (default from settings).
            answer_correctness_threshold: Minimum answer correctness to pass (default from settings).
        """
        self.source_recall_threshold = source_recall_threshold or settings.eval_source_recall_threshold
        self.answer_correctness_threshold = answer_correctness_threshold or settings.eval_answer_correctness_threshold

        logger.info(
            "Initialized Evaluator with thresholds: source_recall=%.2f, answer_correctness=%.2f",
            self.source_recall_threshold,
            self.answer_correctness_threshold,
        )

    def _compute_source_recall(
        self,
        expected_sources: list[str],
        retrieved_sources: list[str],
    ) -> SourceRecallMetrics:
        """
        Compute source retrieval recall, precision, and F1.

        Args:
            expected_sources: List of expected source IDs.
            retrieved_sources: List of retrieved source IDs.

        Returns:
            SourceRecallMetrics with recall, precision, F1.
        """
        expected_set = set(expected_sources)
        retrieved_set = set(retrieved_sources)

        total_expected = len(expected_set)
        total_retrieved = len(retrieved_set)
        matched = len(expected_set & retrieved_set)

        recall = matched / total_expected if total_expected > 0 else 1.0
        precision = matched / total_retrieved if total_retrieved > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return SourceRecallMetrics(
            recall=recall,
            precision=precision,
            f1=f1,
            total_expected=total_expected,
            total_retrieved=total_retrieved,
            matched=matched,
        )

    def _compute_answer_correctness(
        self,
        expected_answer: str,
        generated_answer: str,
    ) -> AnswerCorrectnessMetrics:
        """
        Compute answer correctness using semantic similarity.

        For now, uses a simple keyword overlap approach.
        In production, this would use an LLM-as-judge or embedding-based similarity.

        Args:
            expected_answer: Expected answer from golden set.
            generated_answer: Generated answer from RAG pipeline.

        Returns:
            AnswerCorrectnessMetrics with score and method.
        """
        # Normalize answers for comparison
        expected_lower = expected_answer.lower().strip()
        generated_lower = generated_answer.lower().strip()

        # Exact match check
        if expected_lower == generated_lower:
            return AnswerCorrectnessMetrics(
                score=1.0,
                method="exact_match",
                details={"match_type": "exact"},
            )

        # Keyword-based similarity (simple heuristic)
        expected_words = set(expected_lower.split())
        generated_words = set(generated_lower.split())

        if not expected_words:
            return AnswerCorrectnessMetrics(
                score=0.0,
                method="keyword_overlap",
                details={"reason": "empty_expected_answer"},
            )

        # Calculate Jaccard similarity
        intersection = expected_words & generated_words
        union = expected_words | generated_words
        jaccard = len(intersection) / len(union) if union else 0.0

        # Boost for key fact presence
        key_facts = self._extract_key_facts(expected_answer)
        facts_found = sum(1 for fact in key_facts if fact.lower() in generated_lower)
        fact_boost = facts_found / len(key_facts) if key_facts else 0.0

        # Combined score (weighted)
        score = 0.7 * jaccard + 0.3 * fact_boost

        return AnswerCorrectnessMetrics(
            score=min(1.0, score),
            method="semantic_similarity",
            details={
                "jaccard_similarity": jaccard,
                "key_facts_total": len(key_facts),
                "key_facts_found": facts_found,
                "fact_boost": fact_boost,
            },
        )

    def _extract_key_facts(self, text: str) -> list[str]:
        """
        Extract key facts from expected answer for correctness checking.

        Simple heuristic: proper nouns, numbers, capitalized words.
        """
        import re

        # Extract capitalized words (likely proper nouns)
        proper_nouns = re.findall(r"\b[A-Z][a-z]+\b", text)

        # Extract numbers
        numbers = re.findall(r"\b\d+(?:\.\d+)?\b", text)

        # Combine and deduplicate
        key_facts = list(set(proper_nouns + numbers))

        # Filter out common words
        stop_words = {"The", "A", "An", "Is", "Are", "Was", "Were", "In", "On", "At", "To", "For", "Of", "And", "Or", "But"}
        key_facts = [fact for fact in key_facts if fact not in stop_words]

        return key_facts

    async def _evaluate_item(
        self,
        item: GoldenSetItem,
        user_id: str,
    ) -> EvaluationItemResult:
        """
        Evaluate a single golden set item.

        Args:
            item: Golden set item to evaluate.
            user_id: User ID for the query.

        Returns:
            EvaluationItemResult with metrics.
        """
        start_time = time.time()

        # Run the RAG query pipeline
        response = await query_rag(
            question=item.question,
            user_id=user_id,
            include_citations=True,
        )

        latency_ms = int((time.time() - start_time) * 1000)

        # Extract retrieved source IDs from citations
        retrieved_sources = [c.document_id for c in response.citations]

        # Compute metrics
        source_recall = self._compute_source_recall(item.expected_sources, retrieved_sources)
        answer_correctness = self._compute_answer_correctness(item.expected_answer, response.answer)

        # Determine if item passed
        passed = (
            source_recall.recall >= self.source_recall_threshold
            and answer_correctness.score >= self.answer_correctness_threshold
        )

        return EvaluationItemResult(
            item_id=item.id,
            question=item.question,
            generated_answer=response.answer,
            expected_answer=item.expected_answer,
            retrieved_sources=retrieved_sources,
            expected_sources=item.expected_sources,
            source_recall=source_recall,
            answer_correctness=answer_correctness,
            cost=response.cost_estimate,
            latency_ms=latency_ms,
            passed=passed,
        )

    async def run(
        self,
        golden_set: GoldenSet,
        user_id: str = "eval-user",
        filters: dict[str, Any] | None = None,
    ) -> EvaluationReport:
        """
        Run evaluation on a golden set.

        Args:
            golden_set: GoldenSet to evaluate against.
            user_id: User ID for queries.
            filters: Optional filters (category, difficulty).

        Returns:
            EvaluationReport with overall and per-item metrics.
        """
        started_at = datetime.utcnow()
        run_id = uuid.uuid4()

        # Apply filters if provided
        items = golden_set.items
        if filters:
            if category := filters.get("category"):
                items = [item for item in items if item.category == category]
            if difficulty := filters.get("difficulty"):
                items = [item for item in items if item.difficulty == difficulty]

        logger.info("Starting evaluation run %s with %d items", run_id, len(items))

        # Evaluate each item
        item_results = []
        for item in items:
            logger.debug("Evaluating item %s: %s", item.id, item.question[:50])
            result = await self._evaluate_item(item, user_id)
            item_results.append(result)
            logger.debug(
                "Item %s: recall=%.2f, correctness=%.2f, passed=%s",
                item.id,
                result.source_recall.recall,
                result.answer_correctness.score,
                result.passed,
            )

        completed_at = datetime.utcnow()

        # Compute overall metrics
        total_items = len(item_results)
        passed_items = sum(1 for r in item_results if r.passed)
        failed_items = total_items - passed_items

        overall_source_recall = (
            sum(r.source_recall.recall for r in item_results) / total_items
            if total_items > 0
            else 0.0
        )
        overall_answer_correctness = (
            sum(r.answer_correctness.score for r in item_results) / total_items
            if total_items > 0
            else 0.0
        )
        average_cost = (
            sum(r.cost for r in item_results) / total_items
            if total_items > 0
            else 0.0
        )
        average_latency_ms = (
            sum(r.latency_ms for r in item_results) / total_items
            if total_items > 0
            else 0.0
        )

        # Check for regression
        regression_detected = (
            overall_source_recall < self.source_recall_threshold
            or overall_answer_correctness < self.answer_correctness_threshold
        )

        report = EvaluationReport(
            run_id=run_id,
            started_at=started_at,
            completed_at=completed_at,
            total_items=total_items,
            passed_items=passed_items,
            failed_items=failed_items,
            overall_source_recall=overall_source_recall,
            overall_answer_correctness=overall_answer_correctness,
            average_cost=average_cost,
            average_latency_ms=average_latency_ms,
            item_results=item_results,
            threshold_source_recall=self.source_recall_threshold,
            threshold_answer_correctness=self.answer_correctness_threshold,
            regression_detected=regression_detected,
        )

        logger.info(
            "Evaluation run %s completed: %d/%d passed, source_recall=%.2f, correctness=%.2f, regression=%s",
            run_id,
            passed_items,
            total_items,
            overall_source_recall,
            overall_answer_correctness,
            regression_detected,
        )

        return report


# Convenience function
async def run_evaluation(
    golden_set: GoldenSet,
    user_id: str = "eval-user",
    filters: dict[str, Any] | None = None,
    source_recall_threshold: float | None = None,
    answer_correctness_threshold: float | None = None,
) -> EvaluationReport:
    """Convenience function to run evaluation."""
    evaluator = Evaluator(
        source_recall_threshold=source_recall_threshold,
        answer_correctness_threshold=answer_correctness_threshold,
    )
    return await evaluator.run(golden_set, user_id, filters)
