"""Evaluation package for RAG Assistant."""

from rag_assistant.eval.evaluator import EvaluationReport, Evaluator
from rag_assistant.eval.golden_set import GoldenSet, GoldenSetItem

__all__ = [
    "Evaluator",
    "EvaluationReport",
    "GoldenSet",
    "GoldenSetItem",
]
