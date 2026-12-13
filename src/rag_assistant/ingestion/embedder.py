"""Embedder for generating vector embeddings from text."""

import logging
from abc import ABC, abstractmethod
from typing import List

import httpx
from sentence_transformers import SentenceTransformer

from rag_assistant.core.config import settings

logger = logging.getLogger(__name__)


class Embedder(ABC):
    """Abstract base class for text embedders."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        pass


class SentenceTransformerEmbedder(Embedder):
    """Embedder using sentence-transformers library (local model)."""

    def __init__(self, model_name: str | None = None) -> None:
        """
        Initialize the embedder.

        Args:
            model_name: Name of the sentence-transformers model to use.
                       Defaults to settings.embedding_model.
        """
        self.model_name = model_name or settings.embedding_model
        self._model: SentenceTransformer | None = None
        self._dimension = settings.embedding_dimension

        logger.info("Initializing SentenceTransformerEmbedder with model: %s", self.model_name)

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model."""
        if self._model is None:
            logger.info("Loading sentence transformer model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            # Update dimension from actual model
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info("Model loaded, embedding dimension: %d", self._dimension)
        return self._model

    def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (list of floats).
        """
        if not texts:
            return []

        logger.debug("Generating embeddings for %d texts", len(texts))

        # Process in batches for memory efficiency
        batch_size = settings.embedding_batch_size
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            embeddings = self.model.encode(
                batch,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            all_embeddings.extend(embeddings.tolist())

        logger.debug("Generated %d embeddings of dimension %d", len(all_embeddings), self._dimension)
        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a single query.

        Args:
            query: Query text to embed.

        Returns:
            Embedding vector.
        """
        embeddings = self.embed([query])
        return embeddings[0] if embeddings else [0.0] * self._dimension

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return self._dimension


class OllamaEmbedder(Embedder):
    """Embedder using Ollama API for embeddings."""

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout: int | None = None,
    ) -> None:
        """
        Initialize the Ollama embedder.

        Args:
            base_url: Ollama server base URL. Defaults to settings.ollama_base_url.
            model_name: Ollama model name. Defaults to a suitable embedding model.
            timeout: Request timeout in seconds. Defaults to settings.ollama_timeout.
        """
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model_name = model_name or "nomic-embed-text"
        self.timeout = timeout or settings.ollama_timeout
        self._dimension = settings.embedding_dimension

        logger.info("Initializing OllamaEmbedder: %s@%s", self.model_name, self.base_url)

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Ollama API."""
        if not texts:
            return []

        logger.debug("Generating Ollama embeddings for %d texts", len(texts))

        all_embeddings = []
        for text in texts:
            embedding = self._embed_single(text)
            all_embeddings.append(embedding)

        return all_embeddings

    def _embed_single(self, text: str) -> List[float]:
        """Embed a single text using Ollama."""
        url = f"{self.base_url}/api/embeddings"
        payload = {
            "model": self.model_name,
            "prompt": text,
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                embedding = data.get("embedding", [])
                if not embedding:
                    logger.warning("Empty embedding returned for text: %s...", text[:50])
                    return [0.0] * self._dimension
                return embedding
        except httpx.HTTPError as e:
            logger.error("Ollama embedding request failed: %s", e)
            raise RuntimeError(f"Failed to get embedding from Ollama: {e}") from e

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a query."""
        return self._embed_single(query)

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return self._dimension


class MockEmbedder(Embedder):
    """Mock embedder for testing without actual model."""

    def __init__(self, dimension: int = 384) -> None:
        """Initialize mock embedder."""
        self._dimension = dimension
        logger.info("Initializing MockEmbedder with dimension: %d", dimension)

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate deterministic mock embeddings."""
        embeddings = []
        for i, text in enumerate(texts):
            # Create deterministic embedding based on text hash
            import hashlib
            hash_val = int(hashlib.md5(text.encode()).hexdigest(), 16)
            embedding = [((hash_val >> (j * 4)) & 0xF) / 15.0 for j in range(self._dimension)]
            embeddings.append(embedding)
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        """Generate mock embedding for query."""
        return self.embed([query])[0]

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return self._dimension


def get_embedder() -> Embedder:
    """
    Factory function to get the appropriate embedder based on configuration.

    Returns:
        Embedder instance based on LLM_PROVIDER setting.
    """
    provider = settings.llm_provider.lower()

    if provider == "mock":
        return MockEmbedder(dimension=settings.embedding_dimension)
    elif provider == "ollama":
        # Check if we have an embedding model configured for Ollama
        return OllamaEmbedder(
            base_url=settings.ollama_base_url,
            model_name="nomic-embed-text",  # Default Ollama embedding model
            timeout=settings.ollama_timeout,
        )
    else:
        # Default to local sentence-transformers
        return SentenceTransformerEmbedder(model_name=settings.embedding_model)


# Global embedder instance (lazy initialization)
_embedder: Embedder | None = None


def get_global_embedder() -> Embedder:
    """Get or create the global embedder instance."""
    global _embedder
    if _embedder is None:
        _embedder = get_embedder()
    return _embedder


def reset_global_embedder() -> None:
    """Reset the global embedder (useful for testing)."""
    global _embedder
    _embedder = None


__all__ = [
    "Embedder",
    "SentenceTransformerEmbedder",
    "OllamaEmbedder",
    "MockEmbedder",
    "get_embedder",
    "get_global_embedder",
    "reset_global_embedder",
]
