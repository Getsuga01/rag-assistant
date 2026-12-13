"""Document chunker for splitting text into overlapping chunks."""

import logging
import re
from collections.abc import Generator
from uuid import uuid4

from rag_assistant.core.config import settings
from rag_assistant.ingestion.models import Chunk, ChunkMetadata, DocumentMetadata

logger = logging.getLogger(__name__)


class DocumentChunker:
    """Splits documents into overlapping chunks with preserved metadata."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        """
        Initialize the chunker.

        Args:
            chunk_size: Maximum size of each chunk in characters.
                       Defaults to settings.chunk_size.
            chunk_overlap: Number of characters to overlap between chunks.
                          Defaults to settings.chunk_overlap.
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

        logger.debug(
            "Initialized DocumentChunker: chunk_size=%d, chunk_overlap=%d",
            self.chunk_size,
            self.chunk_overlap,
        )

    def chunk(self, text: str, metadata: DocumentMetadata) -> list[Chunk]:
        """
        Split text into overlapping chunks.

        Args:
            text: The text content to chunk.
            metadata: Document metadata to attach to each chunk.

        Returns:
            List of Chunk objects with content and metadata.

        Raises:
            ValueError: If text is empty or whitespace only.
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        # Normalize whitespace
        normalized_text = self._normalize_whitespace(text)

        # Generate chunks
        raw_chunks = list(self._generate_chunks(normalized_text))

        # Create Chunk objects with metadata
        document_id = getattr(metadata, "document_id", None) or uuid4()
        chunk_metadata = ChunkMetadata(
            document_id=document_id,
            title=metadata.title,
            source=metadata.source,
            tags=metadata.tags,
            user_id=metadata.user_id,
            metadata=metadata.custom_metadata,
        )

        chunks = []
        for index, chunk_text in enumerate(raw_chunks):
            chunk = Chunk(
                content=chunk_text,
                chunk_index=index,
                metadata=chunk_metadata,
            )
            chunks.append(chunk)

        logger.info("Created %d chunks from text of length %d", len(chunks), len(text))
        return chunks

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text."""
        # Replace multiple spaces/tabs with single space
        text = re.sub(r"[ \t]+", " ", text)
        # Replace multiple newlines with double newline (paragraph break)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _generate_chunks(self, text: str) -> Generator[str, None, None]:
        """
        Generate overlapping chunks from text.

        Uses a sliding window approach with overlap, attempting to break
        at sentence boundaries when possible.
        """
        if len(text) <= self.chunk_size:
            yield text
            return

        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            # If not at the end, try to find a good break point
            if end < len(text):
                # Look for sentence boundary within the last 20% of chunk
                search_start = max(start + int(self.chunk_size * 0.8), start)
                break_point = self._find_break_point(text, search_start, end)

                if break_point > start:
                    end = break_point

            chunk = text[start:end].strip()
            if chunk:
                yield chunk

            # Move start position with overlap
            if end >= len(text):
                break

            start = end - self.chunk_overlap
            # Ensure we make progress
            if start <= 0:
                start = end

    def _find_break_point(self, text: str, search_start: int, search_end: int) -> int:
        """
        Find a good break point (sentence boundary) in the text.

        Searches for . ! ? followed by space or newline.
        """
        # Look for sentence endings
        segment = text[search_start:search_end]

        # Find last sentence boundary
        last_match = None
        for match in re.finditer(r"[.!?]\s+", segment):
            last_match = match

        if last_match:
            return search_start + last_match.end()

        # Fallback: look for any whitespace
        last_match = None
        for match in re.finditer(r"\s+", segment):
            last_match = match

        if last_match:
            return search_start + last_match.end()

        # No good break point found
        return search_end


class SemanticChunker(DocumentChunker):
    """Chunker that attempts to keep semantic units together."""

    def _generate_chunks(self, text: str) -> Generator[str, None, None]:
        """
        Generate chunks with semantic awareness.

        Tries to keep paragraphs and sections together.
        """
        # Split by double newlines (paragraphs)
        paragraphs = text.split("\n\n")

        current_chunk = ""
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            # If adding this paragraph exceeds chunk size, yield current chunk
            if current_chunk and len(current_chunk) + len(paragraph) + 2 > self.chunk_size:
                yield current_chunk.strip()
                # Start new chunk with overlap from end of previous
                current_chunk = self._get_overlap(current_chunk) + "\n\n" + paragraph
            else:
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph

        if current_chunk:
            yield current_chunk.strip()

    def _get_overlap(self, text: str) -> str:
        """Get overlap text from end of chunk."""
        if len(text) <= self.chunk_overlap:
            return text
        # Try to get overlap from last sentence
        overlap_region = text[-self.chunk_overlap:]
        match = re.search(r"[.!?]\s+", overlap_region)
        if match:
            return overlap_region[match.end():]
        return overlap_region


def create_chunker(chunk_size: int | None = None, chunk_overlap: int | None = None) -> DocumentChunker:
    """Factory function to create a DocumentChunker."""
    return DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def create_semantic_chunker(chunk_size: int | None = None, chunk_overlap: int | None = None) -> SemanticChunker:
    """Factory function to create a SemanticChunker."""
    return SemanticChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


__all__ = [
    "DocumentChunker",
    "SemanticChunker",
    "create_chunker",
    "create_semantic_chunker",
]
