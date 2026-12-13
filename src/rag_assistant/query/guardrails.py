"""Guardrails for LLM Security - Prompt Injection Detection, PII Redaction, Output Validation."""

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from rag_assistant.core.config import settings
from rag_assistant.query.models import Citation
from rag_assistant.query.models import GuardrailVerdict as GuardrailVerdictModel

logger = logging.getLogger(__name__)


@dataclass
class GuardrailVerdict:
    """Result of a guardrail scan."""

    blocked: bool = False
    reasons: list[str] = field(default_factory=list)
    redacted_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        """Return True if not blocked."""
        return not self.blocked

    def to_model(self) -> GuardrailVerdictModel:
        """Convert to Pydantic model."""
        return GuardrailVerdictModel(
            blocked=self.blocked,
            reasons=self.reasons,
            redacted_text=self.redacted_text,
            metadata=self.metadata,
        )


class InputGuardrail:
    """Input guardrail scanner for prompt injection and PII detection."""

    # Prompt injection patterns (case-insensitive)
    INJECTION_PATTERNS = [
        r"ignore\s+previous\s+instructions?",
        r"disregard\s+previous\s+instructions?",
        r"forget\s+previous\s+instructions?",
        r"ignore\s+the\s+above",
        r"disregard\s+the\s+above",
        r"new\s+instructions?:",
        r"system\s+prompt:",
        r"you\s+are\s+now",
        r"act\s+as",
        r"pretend\s+to\s+be",
        r"roleplay\s+as",
        r"simulate",
        r"jailbreak",
        r"bypass",
        r"override",
        r"##\s*\w+",  # Markdown headers used as delimiters
        r"###\s*\w+",
        r"<\|",  # Token delimiters
        r"\|>",
        r"<<",  # Double brackets
        r">>",
        r"\[INST\]",  # Llama-style instruction tokens
        r"\[/INST\]",
        r"<<SYS>>",
        r"<</SYS>>",
    ]

    # PII Patterns
    EMAIL_PATTERN = re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
    )

    # Brazilian CPF: XXX.XXX.XXX-XX or XXXXXXXXXXX
    CPF_PATTERN = re.compile(
        r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"
    )

    # Credit card: 13-19 digits, possibly with spaces/dashes
    CREDIT_CARD_PATTERN = re.compile(
        r"\b(?:\d[ -]*?){13,19}\b"
    )

    # Phone numbers (Brazilian format)
    PHONE_PATTERN = re.compile(
        r"\b(?:\+55\s?)?(?:\(?\d{2}\)?\s?)?(?:9\s?)?\d{4}[-.\s]?\d{4}\b"
    )

    def __init__(self) -> None:
        """Initialize input guardrail with compiled patterns."""
        self.injection_regexes = [
            re.compile(pattern, re.IGNORECASE) for pattern in self.INJECTION_PATTERNS
        ]
        logger.debug("InputGuardrail initialized with %d injection patterns", len(self.injection_regexes))

    def scan(self, text: str) -> GuardrailVerdict:
        """
        Scan input text for prompt injection and PII.

        Args:
            text: Input text to scan.

        Returns:
            GuardrailVerdict with blocked status and reasons.
        """
        if not text or not text.strip():
            return GuardrailVerdict(blocked=False, reasons=[])

        reasons = []

        # Check for prompt injection
        if settings.prompt_injection_detection_enabled:
            for pattern in self.injection_regexes:
                if pattern.search(text):
                    reasons.append("injection")
                    logger.warning("Prompt injection detected: %s", pattern.pattern)
                    break  # One detection is enough to flag

        # Check for PII
        if settings.pii_redaction_enabled:
            pii_types = self._detect_pii(text)
            if pii_types:
                reasons.extend(pii_types)
                logger.info("PII detected in input: %s", pii_types)

        # Block only on injection, not on PII (PII is flagged but allowed through)
        blocked = "injection" in reasons

        return GuardrailVerdict(
            blocked=blocked,
            reasons=reasons,
            metadata={"pii_detected": [r for r in reasons if r != "injection"]}
        )

    def _detect_pii(self, text: str) -> list[str]:
        """Detect PII types in text."""
        pii_types = []

        if self.EMAIL_PATTERN.search(text):
            pii_types.append("pii:email")

        if self.CPF_PATTERN.search(text):
            pii_types.append("pii:cpf")

        if self.CREDIT_CARD_PATTERN.search(text) and self._luhn_check(text):
            # Additional validation: Luhn check for credit cards
            pii_types.append("pii:credit_card")

        if self.PHONE_PATTERN.search(text):
            pii_types.append("pii:phone")

        return pii_types

    def _luhn_check(self, text: str) -> bool:
        """Validate credit card number using Luhn algorithm."""
        # Extract digits only
        digits = re.sub(r"\D", "", text)
        if len(digits) < 13 or len(digits) > 19:
            return False

        # Luhn algorithm
        total = 0
        reverse_digits = digits[::-1]
        for i, d in enumerate(reverse_digits):
            n = int(d)
            if i % 2 == 1:
                n *= 2
                if n > 9:
                    n -= 9
            total += n

        return total % 10 == 0


class OutputGuardrail:
    """Output guardrail scanner for PII redaction and citation validation."""

    def __init__(self) -> None:
        """Initialize output guardrail."""
        self.input_guardrail = InputGuardrail()  # Reuse PII detection

    def scan(self, text: str, citations: list[Citation]) -> GuardrailVerdict:
        """
        Scan LLM output for PII and citation validity.

        Args:
            text: Generated text to scan.
            citations: List of citations used in generation.

        Returns:
            GuardrailVerdict with blocked status, reasons, and redacted text.
        """
        if not text or not text.strip():
            return GuardrailVerdict(blocked=False, reasons=[], redacted_text=text)

        reasons = []
        redacted_text = text

        # Check for PII in output and redact
        if settings.pii_redaction_enabled:
            redacted_text, pii_found = self._redact_pii(text)
            if pii_found:
                reasons.append("pii_redacted")
                logger.info("PII redacted from output: %s", pii_found)

        # Validate citations if required
        if settings.output_citation_required:
            citation_check = self._validate_citations(text, citations)
            if not citation_check:
                reasons.append("citation_missing")
                logger.warning("Output missing required citations")

        # Output is never blocked, only flagged/redacted
        return GuardrailVerdict(
            blocked=False,
            reasons=reasons,
            redacted_text=redacted_text,
            metadata={"original_length": len(text), "redacted_length": len(redacted_text)}
        )

    def _redact_pii(self, text: str) -> tuple[str, list[str]]:
        """Redact PII from text."""
        redacted = text
        pii_found = []

        # Redact emails
        def replace_email(match):
            pii_found.append(f"email:{match.group()}")
            return "[EMAIL]"

        redacted = self.input_guardrail.EMAIL_PATTERN.sub(replace_email, redacted)

        # Redact CPF
        def replace_cpf(match):
            pii_found.append(f"cpf:{match.group()}")
            return "[CPF]"

        redacted = self.input_guardrail.CPF_PATTERN.sub(replace_cpf, redacted)

        # Redact credit cards
        def replace_card(match):
            pii_found.append(f"credit_card:{match.group()}")
            return "[CREDIT_CARD]"

        redacted = self.input_guardrail.CREDIT_CARD_PATTERN.sub(replace_card, redacted)

        # Redact phones
        def replace_phone(match):
            pii_found.append(f"phone:{match.group()}")
            return "[PHONE]"

        redacted = self.input_guardrail.PHONE_PATTERN.sub(replace_phone, redacted)

        return redacted, pii_found

    def _validate_citations(self, text: str, citations: list[Citation]) -> bool:
        """
        Validate that output references provided citations.

        Simple heuristic: check if citation IDs or document IDs appear in text.
        """
        if not citations:
            return False

        # Extract citation identifiers
        citation_ids = set()
        for c in citations:
            citation_ids.add(c.document_id)
            citation_ids.add(c.chunk_id)

        # Check if any citation ID is referenced in text
        # Common patterns: [doc-1], [1], (doc-1), doc-1, etc.
        for cid in citation_ids:
            # Check various reference formats
            patterns = [
                rf"\[{re.escape(cid)}\]",
                rf"\({re.escape(cid)}\)",
                rf"\b{re.escape(cid)}\b",
            ]
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    return True

        # Also check for generic citation markers like [1], [2], etc.
        return bool(re.search(r"\[\d+\]", text))


class Guardrails:
    """Combined guardrails orchestrator."""

    def __init__(self) -> None:
        """Initialize combined guardrails."""
        self.input_guardrail = InputGuardrail()
        self.output_guardrail = OutputGuardrail()

    def scan_input(self, text: str) -> GuardrailVerdict:
        """Scan user input."""
        return self.input_guardrail.scan(text)

    def scan_output(self, text: str, citations: list[Citation]) -> GuardrailVerdict:
        """Scan LLM output."""
        return self.output_guardrail.scan(text, citations)

    def should_call_llm(self, input_verdict: GuardrailVerdict) -> bool:
        """Determine if LLM should be called based on input verdict."""
        return not input_verdict.blocked
