"""Query Router - Orchestrates the full RAG pipeline."""

import logging
from dataclasses import dataclass

from rag_assistant.query.generator import Generator
from rag_assistant.query.guardrails import Guardrails, GuardrailVerdict
from rag_assistant.query.models import Citation, QueryResponse
from rag_assistant.query.retriever import Retriever

logger = logging.getLogger(__name__)


@dataclass
class PipelineMetrics:
    """Metrics for the query pipeline."""

    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    guardrail_input_time_ms: float = 0.0
    guardrail_output_time_ms: float = 0.0
    total_time_ms: float = 0.0
    tokens_used: int = 0
    cost_estimate: float = 0.0


class QueryRouter:
    """Orchestrates the full RAG query pipeline."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        generator: Generator | None = None,
        guardrails: Guardrails | None = None,
    ) -> None:
        """
        Initialize the query router.

        Args:
            retriever: Retriever instance. Defaults to new instance.
            generator: Generator instance. Defaults to new instance.
            guardrails: Guardrails instance. Defaults to new instance.
        """
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()
        self.guardrails = guardrails or Guardrails()

        logger.info("Initialized QueryRouter")

    async def query_rag(
        self,
        question: str,
        user_id: str,
        top_k: int | None = None,
        filter_tags: list[str] | None = None,
        include_citations: bool = True,
    ) -> QueryResponse:
        """
        Execute the full RAG query pipeline.

        Pipeline steps:
        1. Input guardrail scan (prompt injection, PII)
        2. Vector similarity search + reranking
        3. LLM generation with citations
        4. Output guardrail scan (PII redaction, citation validation)
        5. Cost tracking

        Args:
            question: User question.
            user_id: User identifier for cost tracking and filtering.
            top_k: Number of chunks to retrieve.
            filter_tags: Optional tags to filter documents.
            include_citations: Whether to include citations in response.

        Returns:
            QueryResponse with answer, citations, cost, and guardrail verdict.
        """
        import time
        metrics = PipelineMetrics()
        start_total = time.time()

        logger.info("Processing query for user %s: %s", user_id, question[:100])

        # Step 1: Input guardrail scan
        start = time.time()
        input_verdict = self.guardrails.scan_input(question)
        metrics.guardrail_input_time_ms = (time.time() - start) * 1000

        if not self.guardrails.should_call_llm(input_verdict):
            logger.warning("Query blocked by input guardrail: %s", input_verdict.reasons)
            return QueryResponse(
                answer="Your request was blocked due to security policy violations.",
                citations=[],
                cost_estimate=0.0,
                tokens_used=0,
                guardrail_verdict="blocked: " + ", ".join(input_verdict.reasons),
            )

        # Step 2: Retrieval
        start = time.time()
        results = await self.retriever.retrieve(
            query=question,
            user_id=user_id,
            filter_tags=filter_tags,
            top_k=top_k,
        )
        metrics.retrieval_time_ms = (time.time() - start) * 1000
        logger.debug("Retrieved %d chunks in %.2fms", len(results), metrics.retrieval_time_ms)

        # Step 3: Generation
        start = time.time()
        response = await self.generator.generate(question, results)
        metrics.generation_time_ms = (time.time() - start) * 1000
        metrics.tokens_used = response.tokens_used
        metrics.cost_estimate = response.cost_estimate

        # Step 4: Output guardrail scan
        start = time.time()
        output_verdict = self.guardrails.scan_output(response.answer, response.citations)
        metrics.guardrail_output_time_ms = (time.time() - start) * 1000

        # Apply redaction if needed
        final_answer = output_verdict.redacted_text or response.answer

        # Combine guardrail verdicts
        all_reasons = input_verdict.reasons + output_verdict.reasons
        guardrail_verdict = "passed" if not all_reasons else "flagged: " + ", ".join(all_reasons)

        metrics.total_time_ms = (time.time() - start_total) * 1000

        logger.info(
            "Query completed for user %s in %.2fms (retrieval=%.2fms, generation=%.2fms, tokens=%d, cost=%.4f)",
            user_id,
            metrics.total_time_ms,
            metrics.retrieval_time_ms,
            metrics.generation_time_ms,
            metrics.tokens_used,
            metrics.cost_estimate,
        )

        return QueryResponse(
            answer=final_answer,
            citations=response.citations if include_citations else [],
            cost_estimate=metrics.cost_estimate,
            tokens_used=metrics.tokens_used,
            guardrail_verdict=guardrail_verdict,
        )

    async def scan_input_only(self, text: str) -> GuardrailVerdict:
        """Scan only input (for testing/debugging)."""
        return self.guardrails.scan_input(text)

    async def scan_output_only(self, text: str, citations: list[Citation]) -> GuardrailVerdict:
        """Scan only output (for testing/debugging)."""
        return self.guardrails.scan_output(text, citations)


# Convenience function
async def query_rag(
    question: str,
    user_id: str,
    router: QueryRouter | None = None,
    **kwargs,
) -> QueryResponse:
    """Convenience function for RAG query."""
    router = router or QueryRouter()
    return await router.query_rag(question, user_id, **kwargs)


__all__ = [
    "QueryRouter",
    "PipelineMetrics",
    "query_rag",
]
