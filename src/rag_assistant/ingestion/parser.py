"""Document parser for extracting text from various file formats."""

import io
import logging
from abc import ABC, abstractmethod
from typing import BinaryIO

from pypdf import PdfReader

from rag_assistant.core.config import settings

logger = logging.getLogger(__name__)


class DocumentParser(ABC):
    """Abstract base class for document parsers."""

    @abstractmethod
    def parse(self, content: bytes, filename: str) -> str:
        """Parse document content and return extracted text."""
        pass

    @abstractmethod
    def supports(self, filename: str) -> bool:
        """Check if this parser supports the given filename."""
        pass


class TextParser(DocumentParser):
    """Parser for plain text files (.txt)."""

    def parse(self, content: bytes, filename: str) -> str:
        """Parse text file content."""
        try:
            # Try UTF-8 first
            return content.decode("utf-8")
        except UnicodeDecodeError:
            # Fallback to latin-1
            logger.warning("UTF-8 decode failed for %s, trying latin-1", filename)
            return content.decode("latin-1")

    def supports(self, filename: str) -> bool:
        """Check if file is a text file."""
        return filename.lower().endswith(".txt")


class MarkdownParser(DocumentParser):
    """Parser for Markdown files (.md, .markdown)."""

    def parse(self, content: bytes, filename: str) -> str:
        """Parse markdown file content."""
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            logger.warning("UTF-8 decode failed for %s, trying latin-1", filename)
            return content.decode("latin-1")

    def supports(self, filename: str) -> bool:
        """Check if file is a markdown file."""
        return filename.lower().endswith((".md", ".markdown"))


class PdfParser(DocumentParser):
    """Parser for PDF files (.pdf)."""

    def parse(self, content: bytes, filename: str) -> str:
        """Parse PDF file content and extract text."""
        try:
            pdf_file = io.BytesIO(content)
            reader = PdfReader(pdf_file)

            text_parts = []
            for page_num, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                except Exception as e:
                    logger.warning("Failed to extract text from page %d of %s: %s", page_num, filename, e)

            full_text = "\n\n".join(text_parts)
            if not full_text.strip():
                logger.warning("No text extracted from PDF: %s", filename)

            return full_text
        except Exception as e:
            logger.error("Failed to parse PDF %s: %s", filename, e)
            raise ValueError(f"Failed to parse PDF: {e}") from e

    def supports(self, filename: str) -> bool:
        """Check if file is a PDF."""
        return filename.lower().endswith(".pdf")


class DocumentParserFactory:
    """Factory for creating appropriate document parsers."""

    def __init__(self) -> None:
        self._parsers: list[DocumentParser] = [
            TextParser(),
            MarkdownParser(),
            PdfParser(),
        ]

    def get_parser(self, filename: str) -> DocumentParser:
        """Get the appropriate parser for the given filename."""
        for parser in self._parsers:
            if parser.supports(filename):
                return parser

        raise ValueError(f"No parser available for file: {filename}")

    def parse(self, content: bytes, filename: str) -> str:
        """Parse document using the appropriate parser."""
        parser = self.get_parser(filename)
        logger.info("Parsing %s with %s", filename, parser.__class__.__name__)
        return parser.parse(content, filename)


# Singleton instance
_parser_factory: DocumentParserFactory | None = None


def get_parser_factory() -> DocumentParserFactory:
    """Get the document parser factory singleton."""
    global _parser_factory
    if _parser_factory is None:
        _parser_factory = DocumentParserFactory()
    return _parser_factory


def parse_document(content: bytes, filename: str) -> str:
    """Convenience function to parse a document."""
    factory = get_parser_factory()
    return factory.parse(content, filename)


# Backwards compatibility
class DocumentParser:
    """Legacy interface for document parsing."""

    def __init__(self) -> None:
        self._factory = get_parser_factory()

    def parse(self, content: bytes, filename: str) -> str:
        """Parse document content."""
        return self._factory.parse(content, filename)


# For easy import
__all__ = [
    "DocumentParser",
    "TextParser",
    "MarkdownParser",
    "PdfParser",
    "DocumentParserFactory",
    "get_parser_factory",
    "parse_document",
]
