"""Document Ingestion API Endpoints."""

from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

router = APIRouter(prefix="/documents", tags=["ingestion"])


class DocumentMetadata(BaseModel):
    """Document metadata model."""

    title: str = Field(..., min_length=1, max_length=500)
    source: str | None = None
    tags: list[str] = Field(default_factory=list)
    user_id: str


class DocumentResponse(BaseModel):
    """Document response model."""

    id: UUID
    title: str
    source: str | None
    tags: list[str]
    chunk_count: int
    status: str
    created_at: str


class IngestionStatusResponse(BaseModel):
    """Ingestion status response model."""

    document_id: UUID
    status: str  # pending, processing, completed, failed
    progress: float = 0.0
    chunks_processed: int = 0
    total_chunks: int = 0
    error: str | None = None


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_202_ACCEPTED)
async def ingest_document(
    file: UploadFile = File(...),
    title: str = Form(..., min_length=1, max_length=500),
    source: str | None = Form(None),
    tags: str = Form("", description="Comma-separated tags"),
    user_id: str = Form(..., description="User identifier"),
) -> DocumentResponse:
    """
    Ingest a document for RAG.

    Supported formats: txt, md, pdf
    Process: parse -> chunk -> embed -> store in pgvector
    """
    # Validate file type
    allowed_extensions = {".txt", ".md", ".pdf"}
    file_ext = "." + file.filename.split(".")[-1].lower() if file.filename else ""
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {file_ext}. Allowed: {allowed_extensions}",
        )

    # TODO: Implement actual ingestion pipeline
    # For now, return a mock response
    from datetime import datetime
    from uuid import uuid4

    return DocumentResponse(
        id=uuid4(),
        title=title,
        source=source,
        tags=[t.strip() for t in tags.split(",") if t.strip()],
        chunk_count=0,
        status="pending",
        created_at=datetime.utcnow().isoformat(),
    )


@router.get("/{document_id}/status", response_model=IngestionStatusResponse)
async def get_ingestion_status(document_id: UUID) -> IngestionStatusResponse:
    """Get the status of a document ingestion job."""
    # TODO: Implement status tracking
    return IngestionStatusResponse(
        document_id=document_id,
        status="completed",
        progress=1.0,
        chunks_processed=10,
        total_chunks=10,
    )


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    user_id: str,
    limit: int = 20,
    offset: int = 0,
) -> list[DocumentResponse]:
    """List documents for a user."""
    # TODO: Implement document listing
    return []


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: UUID, user_id: str) -> None:
    """Delete a document and its chunks (requires approval for production)."""
    # TODO: Implement document deletion with approval flow
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Document deletion not yet implemented",
    )
