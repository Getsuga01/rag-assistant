# Makefile for RAG Document Assistant (Python)
# Usage: make <target>

.PHONY: help build test test-unit test-integration lint fmt typecheck security docker-up docker-down clean verify eval

help:
	@echo "RAG Document Assistant - Available targets:"
	@echo "  build              - Install dependencies"
	@echo "  test               - Run all tests"
	@echo "  test-unit          - Run unit tests only"
	@echo "  test-integration   - Run integration tests (requires docker)"
	@echo "  lint               - Run ruff check"
	@echo "  fmt                - Format with ruff"
	@echo "  typecheck          - Run mypy"
	@echo "  security           - Run pip-audit and bandit"
	@echo "  docker-up          - Start services with docker-compose"
	@echo "  docker-down        - Stop services"
	@echo "  eval               - Run golden-set evaluation"
	@echo "  clean              - Clean artifacts"
	@echo "  verify             - Run all CI checks locally"

build:
	pip install -e .[dev]

test: test-unit test-integration

test-unit:
	pytest -v -m "not integration" --cov=src/rag_assistant --cov-report=term-missing

test-integration:
	docker compose --profile mock up -d
	@sleep 10
	pytest -v -m integration
	docker compose --profile mock down

lint:
	ruff check .

fmt:
	ruff format .

typecheck:
	mypy .

security:
	@echo "Auditing the active environment (run 'make build' first)"
	pip-audit
	bandit -r src/rag_assistant

docker-up:
	docker compose --profile mock up -d
	@echo "Waiting for services..."
	@sleep 10
	@curl -sf http://localhost:8000/health || (echo "Health check failed" && exit 1)
	@echo "Services ready!"

docker-down:
	docker compose down -v

eval:
	python -m rag_assistant.api.eval

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml
	docker compose down -v --remove-orphans 2>/dev/null || true

verify: lint fmt typecheck test security
	@echo "All checks passed!"