"""Tests for Golden-Set Evaluation."""

from unittest.mock import MagicMock, patch

import pytest

from rag_assistant.eval.evaluator import EvaluationReport, Evaluator
from rag_assistant.eval.golden_set import GoldenSet, GoldenSetItem


class TestGoldenSet:
    """Tests for GoldenSet loading and management."""

    def test_load_from_json(self, tmp_path):
        """Test loading golden set from JSON file."""
        import json
        golden_set_path = tmp_path / "golden_set.json"
        test_data = [
            {
                "id": "gs-1",
                "question": "What is the capital of Brazil?",
                "expected_answer": "The capital of Brazil is Brasília.",
                "expected_sources": ["doc-1"],
                "category": "geography",
                "difficulty": "easy",
            }
        ]
        golden_set_path.write_text(json.dumps(test_data))

        golden_set = GoldenSet.load(golden_set_path)
        assert len(golden_set.items) == 1
        assert golden_set.items[0].id == "gs-1"
        assert golden_set.items[0].question == "What is the capital of Brazil?"

    def test_load_from_yaml(self, tmp_path):
        """Test loading golden set from YAML file."""
        import yaml
        golden_set_path = tmp_path / "golden_set.yaml"
        test_data = [
            {
                "id": "gs-1",
                "question": "What is the capital of Brazil?",
                "expected_answer": "The capital of Brazil is Brasília.",
                "expected_sources": ["doc-1"],
                "category": "geography",
                "difficulty": "easy",
            }
        ]
        golden_set_path.write_text(yaml.dump(test_data))

        golden_set = GoldenSet.load(golden_set_path)
        assert len(golden_set.items) == 1
        assert golden_set.items[0].id == "gs-1"

    def test_filter_by_category(self):
        """Test filtering golden set items by category."""
        items = [
            GoldenSetItem(id="gs-1", question="Q1", expected_answer="A1", expected_sources=["doc-1"], category="geography"),
            GoldenSetItem(id="gs-2", question="Q2", expected_answer="A2", expected_sources=["doc-2"], category="astronomy"),
        ]
        golden_set = GoldenSet(items=items)

        filtered = golden_set.filter(category="geography")
        assert len(filtered.items) == 1
        assert filtered.items[0].category == "geography"

    def test_filter_by_difficulty(self):
        """Test filtering golden set items by difficulty."""
        items = [
            GoldenSetItem(id="gs-1", question="Q1", expected_answer="A1", expected_sources=["doc-1"], difficulty="easy"),
            GoldenSetItem(id="gs-2", question="Q2", expected_answer="A2", expected_sources=["doc-2"], difficulty="hard"),
        ]
        golden_set = GoldenSet(items=items)

        filtered = golden_set.filter(difficulty="easy")
        assert len(filtered.items) == 1
        assert filtered.items[0].difficulty == "easy"


class TestEvaluator:
    """Tests for the Evaluator class."""

    @pytest.fixture
    def golden_set(self) -> GoldenSet:
        """Create a sample golden set for testing."""
        items = [
            GoldenSetItem(
                id="gs-1",
                question="What is the capital of Brazil?",
                expected_answer="The capital of Brazil is Brasília.",
                expected_sources=["doc-1"],
                category="geography",
                difficulty="easy",
            ),
            GoldenSetItem(
                id="gs-2",
                question="What is the largest planet?",
                expected_answer="Jupiter is the largest planet in our solar system.",
                expected_sources=["doc-2"],
                category="astronomy",
                difficulty="easy",
            ),
        ]
        return GoldenSet(items=items)

    @pytest.fixture
    def mock_query_rag(self):
        """Mock the query_rag function for controlled testing."""
        with patch("rag_assistant.eval.evaluator.query_rag") as mock:
            yield mock

    @pytest.mark.asyncio
    async def test_evaluator_runs_on_golden_set(self, golden_set: GoldenSet, mock_query_rag):
        """Test that evaluator runs query pipeline for each golden set item."""
        # Mock responses - one good, one bad
        mock_query_rag.side_effect = [
            # Good answer with correct source
            MagicMock(
                answer="The capital of Brazil is Brasília.",
                citations=[MagicMock(document_id="doc-1", chunk_id="chunk-1")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
            # Bad answer with wrong source
            MagicMock(
                answer="Mars is the largest planet.",
                citations=[MagicMock(document_id="doc-3", chunk_id="chunk-3")],
                cost_estimate=0.002,
                tokens_used=150,
                guardrail_verdict="passed",
            ),
        ]

        evaluator = Evaluator(
            source_recall_threshold=0.80,
            answer_correctness_threshold=0.75,
        )
        report = await evaluator.run(golden_set, user_id="eval-user")

        assert isinstance(report, EvaluationReport)
        assert report.total_items == 2
        assert mock_query_rag.call_count == 2

    @pytest.mark.asyncio
    async def test_eval_regression_threshold_source_recall(self, golden_set: GoldenSet, mock_query_rag):
        """
        Test that evaluator fails CI if source recall is below threshold.

        This is the primary test from the plan:
        - Runs eval on golden set with known-good and known-bad answers
        - Asserts recall >= threshold and fails CI if below
        """
        # Both answers retrieve correct sources (high recall)
        mock_query_rag.side_effect = [
            MagicMock(
                answer="The capital of Brazil is Brasília.",
                citations=[MagicMock(document_id="doc-1", chunk_id="chunk-1")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
            MagicMock(
                answer="Jupiter is the largest planet in our solar system.",
                citations=[MagicMock(document_id="doc-2", chunk_id="chunk-2")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
        ]

        evaluator = Evaluator(
            source_recall_threshold=0.80,
            answer_correctness_threshold=0.75,
        )
        report = await evaluator.run(golden_set, user_id="eval-user")

        # With correct sources, recall should be 1.0 >= 0.80
        assert report.overall_source_recall >= 0.80
        assert report.regression_detected is False

    @pytest.mark.asyncio
    async def test_eval_fails_on_low_source_recall(self, golden_set: GoldenSet, mock_query_rag):
        """Test that evaluator detects regression when source recall is below threshold."""
        # Both answers retrieve WRONG sources (low recall)
        mock_query_rag.side_effect = [
            MagicMock(
                answer="The capital of Brazil is Brasília.",
                citations=[MagicMock(document_id="wrong-doc", chunk_id="chunk-1")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
            MagicMock(
                answer="Jupiter is the largest planet in our solar system.",
                citations=[MagicMock(document_id="wrong-doc", chunk_id="chunk-2")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
        ]

        evaluator = Evaluator(
            source_recall_threshold=0.80,
            answer_correctness_threshold=0.75,
        )
        report = await evaluator.run(golden_set, user_id="eval-user")

        # With wrong sources, recall should be 0.0 < 0.80
        assert report.overall_source_recall < 0.80
        assert report.regression_detected is True

    @pytest.mark.asyncio
    async def test_eval_answer_correctness_semantic_match(self, golden_set: GoldenSet, mock_query_rag):
        """Test answer correctness evaluation with semantic similarity."""
        # Answer is semantically correct but phrased differently
        mock_query_rag.side_effect = [
            MagicMock(
                answer="Brazil's capital city is Brasília.",
                citations=[MagicMock(document_id="doc-1", chunk_id="chunk-1")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
            MagicMock(
                answer="Jupiter is the largest planet in our solar system.",
                citations=[MagicMock(document_id="doc-2", chunk_id="chunk-2")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
        ]

        evaluator = Evaluator(
            source_recall_threshold=0.80,
            answer_correctness_threshold=0.75,
        )
        report = await evaluator.run(golden_set, user_id="eval-user")

        # Should pass both thresholds
        assert report.overall_answer_correctness >= 0.75
        assert report.regression_detected is False

    @pytest.mark.asyncio
    async def test_eval_answer_correctness_fails_on_wrong_answer(self, golden_set: GoldenSet, mock_query_rag):
        """Test that evaluator detects wrong answers."""
        # Answers are factually incorrect
        mock_query_rag.side_effect = [
            MagicMock(
                answer="The capital of Brazil is Rio de Janeiro.",  # Wrong!
                citations=[MagicMock(document_id="doc-1", chunk_id="chunk-1")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
            MagicMock(
                answer="Saturn is the largest planet.",  # Wrong!
                citations=[MagicMock(document_id="doc-2", chunk_id="chunk-2")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
        ]

        evaluator = Evaluator(
            source_recall_threshold=0.80,
            answer_correctness_threshold=0.75,
        )
        report = await evaluator.run(golden_set, user_id="eval-user")

        # Should fail answer correctness threshold
        assert report.overall_answer_correctness < 0.75
        assert report.regression_detected is True

    @pytest.mark.asyncio
    async def test_eval_report_includes_per_item_results(self, golden_set: GoldenSet, mock_query_rag):
        """Test that evaluation report includes detailed per-item results."""
        mock_query_rag.side_effect = [
            MagicMock(
                answer="The capital of Brazil is Brasília.",
                citations=[MagicMock(document_id="doc-1", chunk_id="chunk-1")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
            MagicMock(
                answer="Jupiter is the largest planet.",
                citations=[MagicMock(document_id="doc-2", chunk_id="chunk-2")],
                cost_estimate=0.002,
                tokens_used=150,
                guardrail_verdict="passed",
            ),
        ]

        evaluator = Evaluator()
        report = await evaluator.run(golden_set, user_id="eval-user")

        assert len(report.item_results) == 2
        for item_result in report.item_results:
            assert item_result.item_id in ["gs-1", "gs-2"]
            assert item_result.question
            assert item_result.generated_answer
            assert item_result.expected_answer
            assert isinstance(item_result.source_recall.recall, float)
            assert isinstance(item_result.answer_correctness.score, float)
            assert item_result.cost >= 0
            assert item_result.latency_ms >= 0
            assert isinstance(item_result.passed, bool)

    @pytest.mark.asyncio
    async def test_eval_tracks_cost_and_latency(self, golden_set: GoldenSet, mock_query_rag):
        """Test that evaluator tracks cost and latency per item and overall."""
        from unittest.mock import MagicMock

        # Create mock responses with non-zero latency
        mock_responses = [
            MagicMock(
                answer="The capital of Brazil is Brasília.",
                citations=[MagicMock(document_id="doc-1", chunk_id="chunk-1")],
                cost_estimate=0.001,
                tokens_used=100,
                guardrail_verdict="passed",
            ),
            MagicMock(
                answer="Jupiter is the largest planet.",
                citations=[MagicMock(document_id="doc-2", chunk_id="chunk-2")],
                cost_estimate=0.002,
                tokens_used=150,
                guardrail_verdict="passed",
            ),
        ]
        mock_query_rag.side_effect = mock_responses

        evaluator = Evaluator()
        report = await evaluator.run(golden_set, user_id="eval-user")

        assert report.average_cost > 0
        # Latency may be 0 in fast tests, just check it's tracked (>= 0)
        assert report.average_latency_ms >= 0
        assert all(r.cost >= 0 for r in report.item_results)
        assert all(r.latency_ms >= 0 for r in report.item_results)


class TestEvaluatorIntegration:
    """Integration-style tests for evaluator (require database)."""

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_full_evaluation_with_real_pipeline(self):
        """
        Full integration test with real RAG pipeline.
        Requires running PostgreSQL, Redis, and Ollama.
        """
        pytest.skip("Integration test requires running services")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
