"""Retriever for RAG - Vector similarity search with reranking."""

import logging
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select

from rag_assistant.core.config import settings
from rag_assistant.db.session import get_db_session_context
from rag_assistant.ingestion.embedder import Embedder, get_global_embedder
from rag_assistant.ingestion.models import (
    ChunkMetadata,
    ChunkRecord,
    DocumentRecord,
    IngestedDocument,
    SimilaritySearchResult,
)

logger = logging.getLogger(__name__)


@dataclass
class RetrievalConfig:
    """Configuration for retrieval."""

    top_k: int = 5
    rerank_top_k: int = 3
    similarity_threshold: float = 0.7
    enable_rerank: bool = True


class Retriever:
    """Retrieves relevant document chunks using vector similarity search + reranking."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        """
        Initialize the retriever.

        Args:
            embedder: Embedder instance for query embedding. Defaults to global embedder.
            config: Retrieval configuration. Defaults to settings.
        """
        self.embedder = embedder or get_global_embedder()
        self.config = config or RetrievalConfig(
            top_k=settings.retrieval_top_k,
            rerank_top_k=settings.rerank_top_k,
            similarity_threshold=settings.similarity_threshold,
        )

        logger.info("Initialized Retriever with top_k=%d, rerank_top_k=%d", self.config.top_k, self.config.rerank_top_k)

    async def retrieve(
        self,
        query: str,
        user_id: str | None = None,
        filter_tags: list[str] | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> list[SimilaritySearchResult]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: Search query text.
            user_id: Optional user ID to filter by.
            filter_tags: Optional tags to filter by.
            top_k: Override default top_k.
            similarity_threshold: Override default similarity threshold.

        Returns:
            List of SimilaritySearchResult with chunks and scores, reranked.
        """
        k = top_k or self.config.top_k
        threshold = similarity_threshold or self.config.similarity_threshold

        logger.debug("Retrieving for query: %s (k=%d, threshold=%.2f)", query, k, threshold)

        # Generate query embedding
        query_embedding = self.embedder.embed_query(query)

        async with get_db_session_context() as session:
            # Build the base query
            stmt = select(
                ChunkRecord.id,
                ChunkRecord.document_id,
                ChunkRecord.chunk_index,
                ChunkRecord.content,
                ChunkRecord.embedding,
                ChunkRecord.custom_metadata,
                ChunkRecord.created_at,
                DocumentRecord.title,
                DocumentRecord.source,
                DocumentRecord.tags,
                DocumentRecord.user_id,
                DocumentRecord.custom_metadata.label("doc_metadata"),
                (1 - ChunkRecord.embedding.cosine_distance(query_embedding)).label("score"),
            ).join(DocumentRecord, ChunkRecord.document_id == DocumentRecord.id)

            # Apply filters
            if user_id:
                stmt = stmt.where(DocumentRecord.user_id == user_id)

            if filter_tags:
                stmt = stmt.where(DocumentRecord.tags.op("&&")(filter_tags))

            # Apply similarity threshold
            stmt = stmt.where(
                (1 - ChunkRecord.embedding.cosine_distance(query_embedding)) >= threshold
            )

            # Order by similarity (highest first) and limit to top_k for initial retrieval
            # We fetch more than needed for reranking
            initial_limit = max(k * 3, k + 5) if self.config.enable_rerank else k
            stmt = stmt.order_by(
                ChunkRecord.embedding.cosine_distance(query_embedding)
            ).limit(initial_limit)

            result = await session.execute(stmt)
            rows = result.all()

            # Convert to SimilaritySearchResult objects
            results = []
            for row in rows:
                chunk_metadata = ChunkMetadata(
                    document_id=row.document_id,
                    title=row.title,
                    source=row.source,
                    tags=row.tags or [],
                    user_id=row.user_id,
                    metadata=row.custom_metadata or {},
                )

                chunk = IngestedDocument(
                    id=row.id,
                    document_id=row.document_id,
                    chunk_index=row.chunk_index,
                    content=row.content,
                    embedding=list(row.embedding) if row.embedding else None,
                    metadata=chunk_metadata,
                    created_at=row.created_at,
                )

                results.append(SimilaritySearchResult(chunk=chunk, score=row.score))

            logger.debug("Initial retrieval found %d chunks", len(results))

            # Rerank if enabled
            if self.config.enable_rerank and len(results) > self.config.rerank_top_k:
                results = self._rerank(query, results)

            # Return top-k after reranking
            final_results = results[:k]
            logger.debug("Returning %d results after reranking", len(final_results))
            return final_results

    def _rerank(self, query: str, results: list[SimilaritySearchResult]) -> list[SimilaritySearchResult]:
        """
        Rerank results using cross-encoder or simple heuristic.

        For now, uses a simple heuristic based on:
        - Original similarity score (cosine)
        - Keyword overlap boost
        - Position/chunk index preference (earlier chunks often more relevant)

        In production, this would use a cross-encoder model like:
        - sentence-transformers/cross-encoder/ms-marco-MiniLM-L-6-v2
        - Or a lightweight reranker like bge-reranker-base
        """
        if not results:
            return results

        query_lower = query.lower()
        query_words = set(query_lower.split())

        reranked = []
        for result in results:
            score = result.score

            # Keyword overlap boost
            content_lower = result.chunk.content.lower()
            content_words = set(content_lower.split())
            overlap = len(query_words & content_words)
            if query_words:
                overlap_ratio = overlap / len(query_words)
                score += overlap_ratio * 0.1  # Boost up to 0.1 for full overlap

            # Prefer earlier chunks (often contain summary/intro)
            chunk_index_penalty = result.chunk.chunk_index * 0.01
            score -= chunk_index_penalty

            # Boost if query appears verbatim in content
            if query_lower in content_lower:
                score += 0.15

            reranked.append((score, result))

        # Sort by reranked score (descending)
        reranked.sort(key=lambda x: x[0], reverse=True)

        # Return results with updated scores
        final_results = []
        for new_score, result in reranked:
            # Create new result with updated score
            final_results.append(SimilaritySearchResult(chunk=result.chunk, score=new_score))

        logger.debug("Reranked %d results", len(final_results))
        return final_results

    async def retrieve_by_document(
        self,
        document_id: UUID,
        query: str,
        top_k: int = 5,
    ) -> list[SimilaritySearchResult]:
        """
        Retrieve chunks from a specific document.

        Args:
            document_id: Document ID to search within.
            query: Search query.
            top_k: Number of results.

        Returns:
            List of matching chunks from the document.
        """
        query_embedding = self.embedder.embed_query(query)

        async with get_db_session_context() as session:
            stmt = select(
                ChunkRecord.id,
                ChunkRecord.document_id,
                ChunkRecord.chunk_index,
                ChunkRecord.content,
                ChunkRecord.embedding,
                ChunkRecord.custom_metadata,
                ChunkRecord.created_at,
                DocumentRecord.title,
                DocumentRecord.source,
                DocumentRecord.tags,
                DocumentRecord.user_id,
                DocumentRecord.custom_metadata.label("doc_metadata"),
                (1 - ChunkRecord.embedding.cosine_distance(query_embedding)).label("score"),
            ).join(DocumentRecord, ChunkRecord.document_id == DocumentRecord.id)

            stmt = stmt.where(ChunkRecord.document_id == document_id)
            stmt = stmt.order_by(
                ChunkRecord.embedding.cosine_distance(query_embedding)
            ).limit(top_k)

            result = await session.execute(stmt)
            rows = result.all()

            results = []
            for row in rows:
                chunk_metadata = ChunkMetadata(
                    document_id=row.document_id,
                    title=row.title,
                    source=row.source,
                    tags=row.tags or [],
                    user_id=row.user_id,
                    metadata=row.custom_metadata or {},
                )

                chunk = IngestedDocument(
                    id=row.id,
                    document_id=row.document_id,
                    chunk_index=row.chunk_index,
                    content=row.content,
                    embedding=list(row.embedding) if row.embedding else None,
                    metadata=chunk_metadata,
                    created_at=row.created_at,
                )

                results.append(SimilaritySearchResult(chunk=chunk, score=row.score))

            return results


# Convenience function
async def retrieve(
    query: str,
    user_id: str | None = None,
    top_k: int | None = None,
    retriever: Retriever | None = None,
) -> list[SimilaritySearchResult]:
    """Convenience function for retrieval."""
    retriever = retriever or Retriever()
    return await retriever.retrieve(query, user_id, top_k=top_k)


__all__ = [
    "Retriever",
    "RetrievalConfig",
    "retrieve",
]
