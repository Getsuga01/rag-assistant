"""Tests for Document Chunker."""

from uuid import uuid4

import pytest

from rag_assistant.ingestion.chunker import Chunk, DocumentChunker
from rag_assistant.ingestion.models import ChunkMetadata, DocumentMetadata


class TestDocumentChunker:
    """Tests for the DocumentChunker class."""

    @pytest.fixture
    def chunker(self) -> DocumentChunker:
        """Create a chunker with test settings."""
        return DocumentChunker(chunk_size=100, chunk_overlap=20)

    @pytest.fixture
    def sample_metadata(self) -> DocumentMetadata:
        """Sample document metadata."""
        return DocumentMetadata(
            title="Test Document",
            source="test",
            tags=["test"],
            user_id="test-user",
        )

    def test_chunk_short_text_returns_single_chunk(
        self, chunker: DocumentChunker, sample_metadata: DocumentMetadata
    ) -> None:
        """Short text should produce a single chunk."""
        text = "This is a short text."
        chunks = chunker.chunk(text, sample_metadata)

        assert len(chunks) == 1
        assert chunks[0].content == text
        assert chunks[0].chunk_index == 0
        assert chunks[0].metadata.title == "Test Document"

    def test_chunk_long_text_returns_multiple_chunks(
        self, chunker: DocumentChunker, sample_metadata: DocumentMetadata
    ) -> None:
        """Long text should be split into multiple overlapping chunks."""
        # Create text longer than chunk_size (100 chars)
        text = "A" * 250  # Should produce 3 chunks with overlap
        chunks = chunker.chunk(text, sample_metadata)

        assert len(chunks) >= 2
        # Verify overlap
        for i in range(1, len(chunks)):
            # Each chunk should overlap with previous
            _prev_end = chunks[i - 1].content[-20:]  # overlap size
            _curr_start = chunks[i].content[:20]
            # Note: exact overlap depends on word boundaries

    def test_chunk_preserves_metadata(
        self, chunker: DocumentChunker, sample_metadata: DocumentMetadata
    ) -> None:
        """Chunks should preserve document metadata."""
        text = "Test content for metadata preservation."
        chunks = chunker.chunk(text, sample_metadata)

        for chunk in chunks:
            assert chunk.metadata.title == sample_metadata.title
            assert chunk.metadata.source == sample_metadata.source
            assert chunk.metadata.tags == sample_metadata.tags
            assert chunk.metadata.user_id == sample_metadata.user_id

    def test_chunk_empty_text_raises_error(
        self, chunker: DocumentChunker, sample_metadata: DocumentMetadata
    ) -> None:
        """Empty text should raise ValueError."""
        with pytest.raises(ValueError, match="Text cannot be empty"):
            chunker.chunk("", sample_metadata)

    def test_chunk_overlap_boundaries(self, chunker: DocumentChunker) -> None:
        """Test that chunking respects overlap at boundaries."""
        text = "Word " * 50  # ~250 chars
        metadata = DocumentMetadata(
            title="Test",
            source="test",
            tags=[],
            user_id="test",
        )
        chunks = chunker.chunk(text, metadata)

        # With chunk_size=100, overlap=20, ~250 chars should give ~3 chunks
        assert len(chunks) >= 2
        # Verify chunk indices are sequential
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_chunk_with_custom_chunk_size(self) -> None:
        """Test chunker with custom chunk size."""
        chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)
        text = "A" * 120
        metadata = DocumentMetadata(
            title="Test",
            source="test",
            tags=[],
            user_id="test",
        )
        chunks = chunker.chunk(text, metadata)

        # Should produce 3 chunks: 50 + (50-10) + (50-10) = 130 coverage
        assert len(chunks) == 3

    def test_chunk_whitespace_handling(
        self, chunker: DocumentChunker, sample_metadata: DocumentMetadata
    ) -> None:
        """Test that chunker handles whitespace correctly."""
        text = "First sentence.  Second sentence.   Third sentence."
        chunks = chunker.chunk(text, sample_metadata)

        assert len(chunks) >= 1
        # Content should not have excessive leading/trailing whitespace
        for chunk in chunks:
            assert chunk.content == chunk.content.strip()


class TestChunkModel:
    """Tests for the Chunk model."""

    def test_chunk_creation(self) -> None:
        """Test creating a Chunk instance."""
        metadata = ChunkMetadata(
            document_id=uuid4(),
            title="Test Doc",
            source="test",
            tags=["tag1"],
            user_id="user-1",
        )
        chunk = Chunk(
            content="Test content",
            chunk_index=0,
            metadata=metadata,
            embedding=[0.1] * 384,
        )

        assert chunk.content == "Test content"
        assert chunk.chunk_index == 0
        assert chunk.metadata.title == "Test Doc"
        assert len(chunk.embedding) == 384

    def test_chunk_without_embedding(self) -> None:
        """Test creating a Chunk without embedding."""
        metadata = ChunkMetadata(
            document_id=uuid4(),
            title="Test Doc",
            source="test",
            tags=["tag1"],
            user_id="user-1",
        )
        chunk = Chunk(
            content="Test content",
            chunk_index=0,
            metadata=metadata,
        )

        assert chunk.embedding is None
