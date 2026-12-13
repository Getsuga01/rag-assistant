"""Data models for document ingestion pipeline."""

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict


class DocumentMetadata(BaseModel):
    """Metadata for a document being ingested."""

    title: str = Field(..., min_length=1, max_length=500)
    source: str | None = None
    tags: list[str] = Field(default_factory=list)
    user_id: str
    custom_metadata: dict[str, Any] = Field(default_factory=dict, alias="metadata")

    model_config = ConfigDict(populate_by_name=True)


class ChunkMetadata(BaseModel):
    """Metadata for a document chunk."""

    document_id: UUID
    title: str
    source: str | None
    tags: list[str]
    user_id: str
    custom_metadata: dict[str, Any] = Field(default_factory=dict, alias="metadata")

    model_config = ConfigDict(populate_by_name=True)


class Chunk(BaseModel):
    """A document chunk with optional embedding."""

    id: UUID = Field(default_factory=uuid4)
    content: str
    chunk_index: int
    metadata: ChunkMetadata
    embedding: list[float] | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)


class IngestedDocument(BaseModel):
    """A document that has been ingested into the system."""

    id: UUID
    document_id: UUID
    chunk_index: int
    content: str
    embedding: list[float] | None = None
    metadata: ChunkMetadata
    created_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)


class DocumentRecord(BaseModel):
    """Document record as stored in database."""

    id: UUID
    title: str
    source: str | None
    tags: list[str]
    user_id: str
    status: str
    chunk_count: int
    custom_metadata: dict[str, Any] = Field(default_factory=dict, alias="metadata")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class ChunkRecord(BaseModel):
    """Chunk record as stored in database."""

    id: UUID
    document_id: UUID
    chunk_index: int
    content: str
    embedding: list[float] | None = None
    custom_metadata: dict[str, Any] = Field(default_factory=dict, alias="metadata")
    created_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class IngestionRequest(BaseModel):
    """Request model for document ingestion."""

    content: str | None = None
    file_content: bytes | None = None
    filename: str | None = None
    metadata: DocumentMetadata

    model_config = ConfigDict(arbitrary_types_allowed=True)


class IngestionResponse(BaseModel):
    """Response model for document ingestion."""

    document_id: UUID
    title: str
    chunk_count: int
    status: str
    message: str = "Document ingested successfully"


class SimilaritySearchRequest(BaseModel):
    """Request model for similarity search."""

    query: str
    k: int = 5
    user_id: str | None = None
    filter_tags: list[str] | None = None
    similarity_threshold: float | None = None


class SimilaritySearchResult(BaseModel):
    """Result model for similarity search."""

    chunk: IngestedDocument
    score: float


class SimilaritySearchResponse(BaseModel):
    """Response model for similarity search."""

    results: list[SimilaritySearchResult]
    query: str
    total_results: int


from enum import Enum


class DocumentStatus(str, Enum):
    """Document ingestion status."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class IngestionStatus(BaseModel):
    """Status of an ingestion job."""

    document_id: UUID
    status: DocumentStatus = DocumentStatus.PENDING
    progress: float = 0.0
    chunks_processed: int = 0
    total_chunks: int = 0
    error: str | None = None
