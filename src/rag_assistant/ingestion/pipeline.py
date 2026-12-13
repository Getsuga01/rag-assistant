"""Document ingestion pipeline orchestrating parse → chunk → embed → store."""

import logging
from contextlib import asynccontextmanager
from typing import List, Optional
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from pgvector.sqlalchemy import Vector

from rag_assistant.core.config import settings
from rag_assistant.db.session import get_db_session_context
from rag_assistant.ingestion.chunker import DocumentChunker, create_chunker
from rag_assistant.ingestion.embedder import Embedder, get_global_embedder
from rag_assistant.ingestion.models import (
    Chunk,
    ChunkMetadata,
    ChunkRecord,
    DocumentMetadata,
    DocumentRecord,
    IngestedDocument,
    IngestionRequest,
    IngestionResponse,
    SimilaritySearchRequest,
    SimilaritySearchResponse,
    SimilaritySearchResult,
)
from rag_assistant.ingestion.parser import DocumentParser, parse_document

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Orchestrates the full document ingestion pipeline."""

    def __init__(
        self,
        parser: Optional[DocumentParser] = None,
        chunker: Optional[DocumentChunker] = None,
        embedder: Optional[Embedder] = None,
    ) -> None:
        """
        Initialize the ingestion pipeline.

        Args:
            parser: Document parser instance. Defaults to global parser.
            chunker: Document chunker instance. Defaults to configured chunker.
            embedder: Embedder instance. Defaults to global embedder.
        """
        self.parser = parser or DocumentParser()
        self.chunker = chunker or create_chunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.embedder = embedder or get_global_embedder()

        logger.info("Initialized IngestionPipeline")

    @asynccontextmanager
    async def _session(self):
        """Get a database session context."""
        async with get_db_session_context() as session:
            yield session

    async def ingest(
        self,
        content: str,
        metadata: DocumentMetadata,
    ) -> IngestionResponse:
        """
        Ingest a text document.

        Args:
            content: Text content of the document.
            metadata: Document metadata.

        Returns:
            IngestionResponse with document details.
        """
        if not content or not content.strip():
            raise ValueError("Content cannot be empty")

        logger.info("Starting ingestion for document: %s", metadata.title)

        async with self._session() as session:
            # Create document record
            document_id = uuid4()
            document = DocumentRecord(
                id=document_id,
                title=metadata.title,
                source=metadata.source,
                tags=metadata.tags,
                user_id=metadata.user_id,
                status="processing",
                chunk_count=0,
                custom_metadata=metadata.custom_metadata,
            )

            session.add(document)
            await session.flush()

            try:
                # Chunk the document
                chunks = self.chunker.chunk(content, metadata)
                logger.info("Created %d chunks", len(chunks))

                # Generate embeddings
                chunk_texts = [chunk.content for chunk in chunks]
                embeddings = self.embedder.embed(chunk_texts)
                logger.info("Generated %d embeddings", len(embeddings))

                # Store chunks with embeddings
                for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                    chunk_record = ChunkRecord(
                        id=uuid4(),
                        document_id=document_id,
                        chunk_index=i,
                        content=chunk.content,
                        embedding=embedding,
                        custom_metadata=chunk.metadata.custom_metadata,
                    )
                    session.add(chunk_record)

                # Update document with chunk count and status
                document.chunk_count = len(chunks)
                document.status = "completed"

                await session.commit()
                await session.refresh(document)

                logger.info("Successfully ingested document %s with %d chunks", document_id, len(chunks))

                return IngestionResponse(
                    document_id=document_id,
                    title=document.title,
                    chunk_count=len(chunks),
                    status="completed",
                )

            except Exception as e:
                logger.error("Ingestion failed for document %s: %s", document_id, e)
                document.status = "failed"
                await session.commit()
                raise

    async def ingest_file(
        self,
        file_content: bytes,
        filename: str,
        metadata: DocumentMetadata,
    ) -> IngestionResponse:
        """
        Ingest a document from file content.

        Args:
            file_content: Raw file bytes.
            filename: Original filename (used to determine parser).
            metadata: Document metadata.

        Returns:
            IngestionResponse with document details.
        """
        logger.info("Parsing file: %s", filename)

        # Parse document
        text_content = parse_document(file_content, filename)

        if not text_content or not text_content.strip():
            raise ValueError(f"No text content extracted from file: {filename}")

        return await self.ingest(text_content, metadata)

    async def similarity_search(
        self,
        query: str,
        k: int = 5,
        user_id: Optional[str] = None,
        filter_tags: Optional[List[str]] = None,
        similarity_threshold: Optional[float] = None,
    ) -> List[IngestedDocument]:
        """
        Perform similarity search on ingested documents.

        Args:
            query: Search query text.
            k: Number of results to return.
            user_id: Optional user ID to filter by.
            filter_tags: Optional tags to filter by.
            similarity_threshold: Optional minimum similarity score.

        Returns:
            List of matching document chunks with scores.
        """
        logger.debug("Performing similarity search for query: %s", query)

        # Generate query embedding
        query_embedding = self.embedder.embed_query(query)

        threshold = similarity_threshold or settings.similarity_threshold

        async with self._session() as session:
            # Build the query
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
                # Filter by tags overlap
                stmt = stmt.where(DocumentRecord.tags.op("&&")(filter_tags))

            # Apply similarity threshold
            stmt = stmt.where(
                (1 - ChunkRecord.embedding.cosine_distance(query_embedding)) >= threshold
            )

            # Order by similarity (highest first) and limit
            stmt = stmt.order_by(
                ChunkRecord.embedding.cosine_distance(query_embedding)
            ).limit(k)

            result = await session.execute(stmt)
            rows = result.all()

            # Convert to IngestedDocument objects
            documents = []
            for row in rows:
                chunk_metadata = ChunkMetadata(
                    document_id=row.document_id,
                    title=row.title,
                    source=row.source,
                    tags=row.tags or [],
                    user_id=row.user_id,
                    metadata=row.custom_metadata or {},
                )

                doc = IngestedDocument(
                    id=row.id,
                    document_id=row.document_id,
                    chunk_index=row.chunk_index,
                    content=row.content,
                    embedding=list(row.embedding) if row.embedding else None,
                    metadata=chunk_metadata,
                    created_at=row.created_at,
                )
                documents.append(doc)

            logger.debug("Found %d matching chunks", len(documents))
            return documents

    async def similarity_search_with_scores(
        self,
        query: str,
        k: int = 5,
        user_id: Optional[str] = None,
        filter_tags: Optional[List[str]] = None,
        similarity_threshold: Optional[float] = None,
    ) -> List[SimilaritySearchResult]:
        """
        Perform similarity search returning results with scores.

        Args:
            query: Search query text.
            k: Number of results to return.
            user_id: Optional user ID to filter by.
            filter_tags: Optional tags to filter by.
            similarity_threshold: Optional minimum similarity score.

        Returns:
            List of SimilaritySearchResult with chunks and scores.
        """
        query_embedding = self.embedder.embed_query(query)
        threshold = similarity_threshold or settings.similarity_threshold

        async with self._session() as session:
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

            if user_id:
                stmt = stmt.where(DocumentRecord.user_id == user_id)

            if filter_tags:
                stmt = stmt.where(DocumentRecord.tags.op("&&")(filter_tags))

            stmt = stmt.where(
                (1 - ChunkRecord.embedding.cosine_distance(query_embedding)) >= threshold
            )

            stmt = stmt.order_by(
                ChunkRecord.embedding.cosine_distance(query_embedding)
            ).limit(k)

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

    async def get_document(self, document_id: UUID) -> Optional[DocumentRecord]:
        """Get a document by ID."""
        async with self._session() as session:
            stmt = select(DocumentRecord).where(DocumentRecord.id == document_id)
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def list_documents(
        self,
        user_id: str,
        limit: int = 20,
        offset: int = 0,
    ) -> List[DocumentRecord]:
        """List documents for a user."""
        async with self._session() as session:
            stmt = (
                select(DocumentRecord)
                .where(DocumentRecord.user_id == user_id)
                .order_by(DocumentRecord.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def delete_document(self, document_id: UUID, user_id: str) -> bool:
        """
        Delete a document and its chunks.

        Args:
            document_id: ID of document to delete.
            user_id: User ID for authorization.

        Returns:
            True if deleted, False if not found.
        """
        async with self._session() as session:
            stmt = select(DocumentRecord).where(
                DocumentRecord.id == document_id,
                DocumentRecord.user_id == user_id,
            )
            result = await session.execute(stmt)
            document = result.scalar_one_or_none()

            if document is None:
                return False

            await session.delete(document)
            await session.commit()
            return True


# Convenience functions
async def ingest_document(
    content: str,
    metadata: DocumentMetadata,
    pipeline: Optional[IngestionPipeline] = None,
) -> IngestionResponse:
    """Convenience function to ingest a document."""
    pipeline = pipeline or IngestionPipeline()
    return await pipeline.ingest(content, metadata)


async def ingest_file(
    file_content: bytes,
    filename: str,
    metadata: DocumentMetadata,
    pipeline: Optional[IngestionPipeline] = None,
) -> IngestionResponse:
    """Convenience function to ingest a file."""
    pipeline = pipeline or IngestionPipeline()
    return await pipeline.ingest_file(file_content, filename, metadata)


async def similarity_search(
    query: str,
    k: int = 5,
    user_id: Optional[str] = None,
    pipeline: Optional[IngestionPipeline] = None,
) -> List[IngestedDocument]:
    """Convenience function for similarity search."""
    pipeline = pipeline or IngestionPipeline()
    return await pipeline.similarity_search(query, k, user_id)


__all__ = [
    "IngestionPipeline",
    "ingest_document",
    "ingest_file",
    "similarity_search",
]
