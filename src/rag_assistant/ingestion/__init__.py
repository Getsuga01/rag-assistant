"""Document Ingestion Module for RAG Assistant.

This module provides the complete document ingestion pipeline:
- Parsing: Extract text from txt, md, pdf files
- Chunking: Split documents into overlapping chunks
- Embedding: Generate vector embeddings using sentence-transformers or Ollama
- Storage: Store chunks with embeddings in PostgreSQL + pgvector
"""

from rag_assistant.ingestion.chunker import (
    DocumentChunker,
    SemanticChunker,
    create_chunker,
    create_semantic_chunker,
)
from rag_assistant.ingestion.embedder import (
    Embedder,
    MockEmbedder,
    OllamaEmbedder,
    SentenceTransformerEmbedder,
    get_embedder,
    get_global_embedder,
)
from rag_assistant.ingestion.models import (
    Chunk,
    ChunkMetadata,
    ChunkRecord,
    DocumentMetadata,
    DocumentRecord,
    IngestedDocument,
    IngestionRequest,
    IngestionResponse,
    IngestionStatus,
    SimilaritySearchRequest,
    SimilaritySearchResponse,
    SimilaritySearchResult,
)
from rag_assistant.ingestion.parser import (
    DocumentParser,
    MarkdownParser,
    PdfParser,
    TextParser,
    get_parser_factory,
    parse_document,
)
from rag_assistant.ingestion.pipeline import (
    IngestionPipeline,
    ingest_document,
    ingest_file,
    similarity_search,
)

__all__ = [
    # Models
    "Chunk",
    "ChunkMetadata",
    "ChunkRecord",
    "DocumentMetadata",
    "DocumentRecord",
    "IngestedDocument",
    "IngestionRequest",
    "IngestionResponse",
    "IngestionStatus",
    "SimilaritySearchRequest",
    "SimilaritySearchResponse",
    "SimilaritySearchResult",
    # Parser
    "DocumentParser",
    "TextParser",
    "MarkdownParser",
    "PdfParser",
    "get_parser_factory",
    "parse_document",
    # Chunker
    "DocumentChunker",
    "SemanticChunker",
    "create_chunker",
    "create_semantic_chunker",
    # Embedder
    "Embedder",
    "SentenceTransformerEmbedder",
    "OllamaEmbedder",
    "MockEmbedder",
    "get_embedder",
    "get_global_embedder",
    # Pipeline
    "IngestionPipeline",
    "ingest_document",
    "ingest_file",
    "similarity_search",
]
