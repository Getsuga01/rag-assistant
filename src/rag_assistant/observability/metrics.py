"""Prometheus Metrics for RAG Assistant.

This module defines and exports Prometheus metrics for:
- Query operations (latency, count, errors)
- Document ingestion (count, latency, errors)
- Evaluation runs (count, scores, thresholds)
- Cost tracking (tokens, estimated cost)
- Rate limiting / quota enforcement
- System health (database, redis, LLM connectivity)

Metrics are exposed at `/metrics` endpoint via FastAPI.
"""

from collections.abc import Callable
from functools import wraps
from typing import Any

from prometheus_client import Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import CollectorRegistry

from rag_assistant.core.config import settings

# Create a custom registry for isolation
registry = CollectorRegistry()

# =============================================================================
# Query Pipeline Metrics
# =============================================================================

query_requests_total = Counter(
    "rag_query_requests_total",
    "Total number of query requests",
    ["status"],  # success, error, blocked
    registry=registry,
)

query_latency_seconds = Histogram(
    "rag_query_latency_seconds",
    "Query request latency in seconds",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
    registry=registry,
)

query_guardrail_blocks_total = Counter(
    "rag_query_guardrail_blocks_total",
    "Total number of requests blocked by guardrails",
    ["guardrail_type"],  # injection, pii, citation
    registry=registry,
)

query_retrieval_latency_seconds = Histogram(
    "rag_query_retrieval_latency_seconds",
    "Document retrieval latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
    registry=registry,
)

query_llm_latency_seconds = Histogram(
    "rag_query_llm_latency_seconds",
    "LLM generation latency in seconds",
    buckets=[0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
    registry=registry,
)

query_retrieved_chunks = Histogram(
    "rag_query_retrieved_chunks",
    "Number of chunks retrieved per query",
    buckets=[1, 2, 3, 5, 10, 20, 50],
    registry=registry,
)

query_citations_count = Histogram(
    "rag_query_citations_count",
    "Number of citations in query response",
    buckets=[0, 1, 2, 3, 5, 10],
    registry=registry,
)

# =============================================================================
# Document Ingestion Metrics
# =============================================================================

ingestion_requests_total = Counter(
    "rag_ingestion_requests_total",
    "Total number of document ingestion requests",
    ["status"],  # success, error, pending
    registry=registry,
)

ingestion_latency_seconds = Histogram(
    "rag_ingestion_latency_seconds",
    "Document ingestion latency in seconds",
    buckets=[1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0],
    registry=registry,
)

ingestion_documents_total = Counter(
    "rag_ingestion_documents_total",
    "Total number of documents ingested",
    ["file_type"],  # txt, pdf, md
    registry=registry,
)

ingestion_chunks_created = Histogram(
    "rag_ingestion_chunks_created",
    "Number of chunks created per document",
    buckets=[1, 2, 5, 10, 20, 50, 100, 200],
    registry=registry,
)

ingestion_embedding_latency_seconds = Histogram(
    "rag_ingestion_embedding_latency_seconds",
    "Embedding generation latency per document in seconds",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
    registry=registry,
)

# =============================================================================
# Evaluation Metrics
# =============================================================================

eval_runs_total = Counter(
    "rag_eval_runs_total",
    "Total number of evaluation runs",
    ["status"],  # success, error, threshold_failed
    registry=registry,
)

eval_source_recall = Gauge(
    "rag_eval_source_recall",
    "Source recall score from last evaluation run",
    registry=registry,
)

eval_answer_correctness = Gauge(
    "rag_eval_answer_correctness",
    "Answer correctness score from last evaluation run",
    registry=registry,
)

eval_source_recall_threshold = Gauge(
    "rag_eval_source_recall_threshold",
    "Configured source recall threshold",
    registry=registry,
)

eval_answer_correctness_threshold = Gauge(
    "rag_eval_answer_correctness_threshold",
    "Configured answer correctness threshold",
    registry=registry,
)

eval_questions_total = Histogram(
    "rag_eval_questions_total",
    "Number of questions in evaluation run",
    buckets=[1, 5, 10, 25, 50, 100, 250],
    registry=registry,
)

eval_latency_seconds = Histogram(
    "rag_eval_latency_seconds",
    "Evaluation run latency in seconds",
    buckets=[1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0],
    registry=registry,
)

# Initialize threshold gauges
eval_source_recall_threshold.set(settings.eval_source_recall_threshold)
eval_answer_correctness_threshold.set(settings.eval_answer_correctness_threshold)


# =============================================================================
# Cost Tracking & Billing Metrics
# =============================================================================

billing_tokens_total = Counter(
    "rag_billing_tokens_total",
    "Total tokens consumed",
    ["user_id", "token_type"],  # input, output
    registry=registry,
)

billing_cost_estimated_total = Counter(
    "rag_billing_cost_estimated_total",
    "Total estimated cost in USD",
    ["user_id"],
    registry=registry,
)

billing_daily_usage = Gauge(
    "rag_billing_daily_usage",
    "Current daily token usage per user",
    ["user_id", "token_type"],
    registry=registry,
)

billing_daily_limit = Gauge(
    "rag_billing_daily_limit",
    "Daily token limit per user",
    ["user_id"],
    registry=registry,
)

billing_quota_exceeded_total = Counter(
    "rag_billing_quota_exceeded_total",
    "Total number of quota exceeded events",
    ["user_id"],
    registry=registry,
)

billing_cost_per_1k_input = Gauge(
    "rag_billing_cost_per_1k_input",
    "Cost per 1K input tokens in USD",
    registry=registry,
)

billing_cost_per_1k_output = Gauge(
    "rag_billing_cost_per_1k_output",
    "Cost per 1K output tokens in USD",
    registry=registry,
)

# Initialize cost gauges
billing_cost_per_1k_input.set(settings.cost_per_1k_input_tokens)
billing_cost_per_1k_output.set(settings.cost_per_1k_output_tokens)


# =============================================================================
# Approval / Human-in-the-Loop Metrics
# =============================================================================

approval_requests_total = Counter(
    "rag_approval_requests_total",
    "Total number of approval requests",
    ["status", "action_type"],  # pending, approved, rejected, executed / delete, modify
    registry=registry,
)

approval_latency_seconds = Histogram(
    "rag_approval_latency_seconds",
    "Time from request to decision in seconds",
    buckets=[1.0, 5.0, 10.0, 30.0, 60.0, 300.0, 900.0, 1800.0, 3600.0],
    registry=registry,
)

# =============================================================================
# System Health Metrics
# =============================================================================

db_connection_pool_usage = Gauge(
    "rag_db_connection_pool_usage",
    "Current database connection pool usage",
    ["state"],  # active, idle, overflow
    registry=registry,
)

redis_connection_status = Gauge(
    "rag_redis_connection_status",
    "Redis connection status (1=connected, 0=disconnected)",
    registry=registry,
)

llm_connection_status = Gauge(
    "rag_llm_connection_status",
    "LLM service connection status (1=connected, 0=disconnected)",
    ["provider"],
    registry=registry,
)

vector_store_size = Gauge(
    "rag_vector_store_size",
    "Total number of vectors in the store",
    registry=registry,
)

# =============================================================================
# HTTP Request Metrics (generic)
# =============================================================================

http_requests_total = Counter(
    "rag_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status_code"],
    registry=registry,
)

http_request_duration_seconds = Histogram(
    "rag_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
    registry=registry,
)

http_requests_in_progress = Gauge(
    "rag_http_requests_in_progress",
    "HTTP requests currently in progress",
    ["method", "endpoint"],
    registry=registry,
)


# =============================================================================
# Helper Functions
# =============================================================================

def record_query_request(status: str, latency: float) -> None:
    """Record a query request metric."""
    query_requests_total.labels(status=status).inc()
    query_latency_seconds.observe(latency)


def record_query_guardrail_block(guardrail_type: str) -> None:
    """Record a guardrail block."""
    query_guardrail_blocks_total.labels(guardrail_type=guardrail_type).inc()


def record_ingestion_request(status: str, latency: float) -> None:
    """Record an ingestion request metric."""
    ingestion_requests_total.labels(status=status).inc()
    ingestion_latency_seconds.observe(latency)


def record_ingestion_document(file_type: str) -> None:
    """Record a document ingestion."""
    ingestion_documents_total.labels(file_type=file_type).inc()


def record_eval_run(
    status: str,
    source_recall: float,
    answer_correctness: float,
    questions_count: int,
    latency: float,
) -> None:
    """Record evaluation run metrics."""
    eval_runs_total.labels(status=status).inc()
    eval_source_recall.set(source_recall)
    eval_answer_correctness.set(answer_correctness)
    eval_questions_total.observe(questions_count)
    eval_latency_seconds.observe(latency)


def record_billing_tokens(user_id: str, input_tokens: int, output_tokens: int) -> None:
    """Record token usage for billing."""
    billing_tokens_total.labels(user_id=user_id, token_type="input").inc(input_tokens)
    billing_tokens_total.labels(user_id=user_id, token_type="output").inc(output_tokens)
    billing_daily_usage.labels(user_id=user_id, token_type="input").inc(input_tokens)
    billing_daily_usage.labels(user_id=user_id, token_type="output").inc(output_tokens)


def record_billing_cost(user_id: str, cost_usd: float) -> None:
    """Record estimated cost."""
    billing_cost_estimated_total.labels(user_id=user_id).inc(cost_usd)


def record_quota_exceeded(user_id: str) -> None:
    """Record quota exceeded event."""
    billing_quota_exceeded_total.labels(user_id=user_id).inc()


def record_approval_request(status: str, action_type: str, latency: float | None = None) -> None:
    """Record approval request metric."""
    approval_requests_total.labels(status=status, action_type=action_type).inc()
    if latency is not None:
        approval_latency_seconds.observe(latency)


def record_http_request(method: str, endpoint: str, status_code: int, duration: float) -> None:
    """Record HTTP request metric."""
    http_requests_total.labels(method=method, endpoint=endpoint, status_code=str(status_code)).inc()
    http_request_duration_seconds.labels(method=method, endpoint=endpoint).observe(duration)


def set_db_pool_usage(active: int, idle: int, overflow: int) -> None:
    """Set database connection pool usage."""
    db_connection_pool_usage.labels(state="active").set(active)
    db_connection_pool_usage.labels(state="idle").set(idle)
    db_connection_pool_usage.labels(state="overflow").set(overflow)


def set_redis_status(connected: bool) -> None:
    """Set Redis connection status."""
    redis_connection_status.set(1 if connected else 0)


def set_llm_status(provider: str, connected: bool) -> None:
    """Set LLM connection status."""
    llm_connection_status.labels(provider=provider).set(1 if connected else 0)


def set_vector_store_size(count: int) -> None:
    """Set vector store size."""
    vector_store_size.set(count)


# =============================================================================
# Decorators for Automatic Metrics
# =============================================================================

F = Callable[..., Any]

def track_query_metrics(func: F) -> F:
    """Decorator to automatically track query metrics."""
    import time

    @wraps(func)
    async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        status = "success"
        try:
            result = await func(*args, **kwargs)
            return result
        except Exception:
            status = "error"
            raise
        finally:
            latency = time.perf_counter() - start
            record_query_request(status, latency)

    @wraps(func)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        status = "success"
        try:
            result = func(*args, **kwargs)
            return result
        except Exception:
            status = "error"
            raise
        finally:
            latency = time.perf_counter() - start
            record_query_request(status, latency)

    import asyncio
    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return sync_wrapper


def track_ingestion_metrics(func: F) -> F:
    """Decorator to automatically track ingestion metrics."""
    import time

    @wraps(func)
    async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        status = "success"
        try:
            result = await func(*args, **kwargs)
            return result
        except Exception:
            status = "error"
            raise
        finally:
            latency = time.perf_counter() - start
            record_ingestion_request(status, latency)

    @wraps(func)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        status = "success"
        try:
            result = func(*args, **kwargs)
            return result
        except Exception:
            status = "error"
            raise
        finally:
            latency = time.perf_counter() - start
            record_ingestion_request(status, latency)

    import asyncio
    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return sync_wrapper


def track_http_metrics(endpoint: str) -> Callable[[F], F]:
    """Decorator to track HTTP endpoint metrics."""
    import time

    def decorator(func: F) -> F:
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            http_requests_in_progress.labels(method="POST", endpoint=endpoint).inc()
            status_code = 200
            try:
                result = await func(*args, **kwargs)
                return result
            except Exception as e:
                status_code = getattr(e, "status_code", 500)
                raise
            finally:
                duration = time.perf_counter() - start
                http_requests_in_progress.labels(method="POST", endpoint=endpoint).dec()
                record_http_request("POST", endpoint, status_code, duration)

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            http_requests_in_progress.labels(method="POST", endpoint=endpoint).inc()
            status_code = 200
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                status_code = getattr(e, "status_code", 500)
                raise
            finally:
                duration = time.perf_counter() - start
                http_requests_in_progress.labels(method="POST", endpoint=endpoint).dec()
                record_http_request("POST", endpoint, status_code, duration)

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


# =============================================================================
# Metrics Export
# =============================================================================

def get_metrics() -> bytes:
    """Generate Prometheus metrics output.

    Returns:
        Metrics in Prometheus text format.
    """
    return generate_latest(registry)


def get_content_type() -> str:
    """Get the Prometheus content type for HTTP response."""
    return "text/plain; version=0.0.4; charset=utf-8"
