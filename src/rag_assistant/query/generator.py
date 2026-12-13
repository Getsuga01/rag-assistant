"""Generator for RAG - LLM answer generation with citations."""

import json
import logging
import time
from dataclasses import dataclass

import httpx

from rag_assistant.core.config import settings
from rag_assistant.ingestion.models import SimilaritySearchResult
from rag_assistant.query.models import Citation, QueryResponse

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """Configuration for generation."""

    model: str = "llama3.2:3b"
    temperature: float = 0.1
    max_tokens: int = 1024
    timeout: int = 120


@dataclass
class GenerationResult:
    """Result of LLM generation."""

    answer: str
    citations: list[Citation]
    tokens_used: int
    cost_estimate: float
    raw_response: str
    model: str


class Generator:
    """Generates answers using LLM with retrieved context and citations."""

    def __init__(
        self,
        config: GenerationConfig | None = None,
    ) -> None:
        """
        Initialize the generator.

        Args:
            config: Generation configuration. Defaults to settings.
        """
        self.config = config or GenerationConfig(
            model=settings.ollama_model,
            timeout=settings.ollama_timeout,
        )
        self.base_url = settings.ollama_base_url.rstrip("/")
        logger.info("Initialized Generator with model: %s", self.config.model)

    def _build_prompt(self, question: str, results: list[SimilaritySearchResult]) -> str:
        """
        Build the RAG prompt with retrieved chunks and citation format.

        Args:
            question: User question.
            results: Retrieved chunks with scores.

        Returns:
            Formatted prompt for LLM.
        """
        # Build context with numbered citations
        context_parts = []
        for i, result in enumerate(results, 1):
            chunk = result.chunk
            # Truncate chunk content if too long
            content = chunk.content
            if len(content) > 1500:
                content = content[:1500] + "..."

            context_parts.append(
                f"[Source {i}]\n"
                f"Document: {chunk.metadata.title}\n"
                f"Content: {content}\n"
                f"Relevance Score: {result.score:.3f}\n"
            )

        context = "\n".join(context_parts)

        prompt = f"""You are a helpful AI assistant that answers questions based on provided source documents.

INSTRUCTIONS:
1. Answer the question using ONLY the information from the provided sources.
2. If the sources don't contain enough information, say "I couldn't find enough information in the provided sources to answer this question."
3. Cite your sources using the format [Source N] where N is the source number.
4. Do not make up information not present in the sources.
5. Be concise and direct.

SOURCES:
{context}

QUESTION: {question}

ANSWER:"""

        return prompt

    def _parse_answer_with_citations(
        self,
        answer: str,
        results: list[SimilaritySearchResult],
    ) -> tuple[str, list[Citation]]:
        """
        Parse LLM answer and extract citations.

        Args:
            answer: Raw LLM answer.
            results: Retrieved results used for generation.

        Returns:
            Tuple of (clean_answer, citations_list).
        """
        citations = []

        # Find citation patterns like [Source 1], [Source 2], etc.
        import re
        citation_pattern = r"\[Source\s+(\d+)\]"
        matches = re.findall(citation_pattern, answer)

        # Map source numbers to actual citations
        for match in matches:
            try:
                source_idx = int(match) - 1
                if 0 <= source_idx < len(results):
                    result = results[source_idx]
                    citation = Citation(
                        document_id=str(result.chunk.document_id),
                        chunk_id=str(result.chunk.id),
                        content=result.chunk.content[:500],  # Truncate for response
                        score=result.score,
                    )
                    # Avoid duplicate citations
                    if citation.chunk_id not in [c.chunk_id for c in citations]:
                        citations.append(citation)
            except (ValueError, IndexError):
                continue

        # If no explicit citations found but we have results, add top result as citation
        if not citations and results:
            result = results[0]
            citations.append(Citation(
                document_id=str(result.chunk.document_id),
                chunk_id=str(result.chunk.id),
                content=result.chunk.content[:500],
                score=result.score,
            ))

        return answer.strip(), citations

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost based on token usage."""
        input_cost = (input_tokens / 1000) * settings.cost_per_1k_input_tokens
        output_cost = (output_tokens / 1000) * settings.cost_per_1k_output_tokens
        return input_cost + output_cost

    async def generate(
        self,
        question: str,
        results: list[SimilaritySearchResult],
    ) -> QueryResponse:
        """
        Generate answer using LLM with retrieved context.

        Args:
            question: User question.
            results: Retrieved chunks.

        Returns:
            QueryResponse with answer, citations, and cost info.
        """
        if not results:
            return QueryResponse(
                answer="I couldn't find relevant information to answer your question.",
                citations=[],
                cost_estimate=0.0,
                tokens_used=0,
                guardrail_verdict="passed",
            )

        # Build prompt
        prompt = self._build_prompt(question, results)

        # Call LLM
        if settings.mock_llm_enabled:
            # Mock response for testing
            answer = settings.mock_llm_response
            tokens_used = 100
        else:
            answer, tokens_used = await self._call_llm(prompt)

        # Parse citations
        clean_answer, citations = self._parse_answer_with_citations(answer, results)

        # Estimate cost (rough approximation)
        # For local models, cost is 0, but we track for consistency
        input_tokens = len(prompt.split()) * 1.3  # Rough approximation
        output_tokens = len(answer.split()) * 1.3
        cost = self._estimate_cost(int(input_tokens), int(output_tokens)) if not settings.mock_llm_enabled else 0.0

        return QueryResponse(
            answer=clean_answer,
            citations=citations,
            cost_estimate=cost,
            tokens_used=tokens_used,
            guardrail_verdict="passed",
        )

    async def _call_llm(self, prompt: str) -> tuple[str, int]:
        """
        Call Ollama API for generation.

        Args:
            prompt: Formatted prompt.

        Returns:
            Tuple of (answer, tokens_used).
        """
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }

        start_time = time.time()
        try:
            async with httpx.AsyncClient(timeout=self.config.timeout) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()

            elapsed = time.time() - start_time
            answer = data.get("response", "").strip()

            # Estimate tokens (Ollama doesn't always return token counts)
            # Using rough approximation: 1 token ~= 0.75 words for English
            prompt_tokens = len(prompt.split()) * 1.3
            completion_tokens = len(answer.split()) * 1.3
            total_tokens = int(prompt_tokens + completion_tokens)

            logger.info("LLM generation completed in %.2fs, ~%d tokens", elapsed, total_tokens)
            return answer, total_tokens

        except httpx.HTTPError as e:
            logger.error("LLM call failed: %s", e)
            raise RuntimeError(f"Failed to generate answer: {e}") from e
        except json.JSONDecodeError as e:
            logger.error("Failed to parse LLM response: %s", e)
            raise RuntimeError(f"Invalid LLM response: {e}") from e

    async def generate_streaming(
        self,
        question: str,
        results: list[SimilaritySearchResult],
    ):
        """
        Generate answer with streaming (for future use).

        Args:
            question: User question.
            results: Retrieved chunks.

        Yields:
            Partial answer chunks.
        """
        # TODO: Implement streaming generation
        # This would use Ollama's streaming API
        pass


# Convenience function
async def generate(
    question: str,
    results: list[SimilaritySearchResult],
    generator: Generator | None = None,
) -> QueryResponse:
    """Convenience function for generation."""
    generator = generator or Generator()
    return await generator.generate(question, results)


__all__ = [
    "Generator",
    "GenerationConfig",
    "GenerationResult",
    "generate",
]
