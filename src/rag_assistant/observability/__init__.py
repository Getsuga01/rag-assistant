"""Observability Package for RAG Assistant.

This package provides:
- Distributed tracing with OpenTelemetry (OTLP export to Tempo/Jaeger)
- Prometheus metrics for monitoring and alerting
- Structured logging correlation with trace context

Usage:
    from rag_assistant.observability import init_tracing, get_metrics, record_query_request
"""

from rag_assistant.observability.metrics import (
    approval_latency_seconds,
    # Approval metrics
    approval_requests_total,
    billing_cost_estimated_total,
    billing_cost_per_1k_input,
    billing_cost_per_1k_output,
    billing_daily_limit,
    billing_daily_usage,
    billing_quota_exceeded_total,
    # Billing metrics
    billing_tokens_total,
    # System health metrics
    db_connection_pool_usage,
    eval_answer_correctness,
    eval_answer_correctness_threshold,
    eval_latency_seconds,
    eval_questions_total,
    # Evaluation metrics
    eval_runs_total,
    eval_source_recall,
    eval_source_recall_threshold,
    get_content_type,
    # Export
    get_metrics,
    http_request_duration_seconds,
    http_requests_in_progress,
    # HTTP metrics
    http_requests_total,
    ingestion_chunks_created,
    ingestion_documents_total,
    ingestion_embedding_latency_seconds,
    ingestion_latency_seconds,
    # Ingestion metrics
    ingestion_requests_total,
    llm_connection_status,
    query_citations_count,
    query_guardrail_blocks_total,
    query_latency_seconds,
    query_llm_latency_seconds,
    # Query metrics
    query_requests_total,
    query_retrieval_latency_seconds,
    query_retrieved_chunks,
    record_approval_request,
    record_billing_cost,
    record_billing_tokens,
    record_eval_run,
    record_http_request,
    record_ingestion_document,
    record_ingestion_request,
    record_query_guardrail_block,
    record_query_request,
    record_quota_exceeded,
    redis_connection_status,
    registry,
    set_db_pool_usage,
    set_llm_status,
    set_redis_status,
    set_vector_store_size,
    track_http_metrics,
    track_ingestion_metrics,
    track_query_metrics,
    vector_store_size,
)
from rag_assistant.observability.trace import (
    get_tracer,
    init_tracing,
    trace_function,
    tracer,
    tracing_lifespan,
)

__all__ = [
    # Tracing
    "init_tracing",
    "get_tracer",
    "tracing_lifespan",
    "trace_function",
    "tracer",
    # Metrics - Query
    "query_requests_total",
    "query_latency_seconds",
    "query_guardrail_blocks_total",
    "query_retrieval_latency_seconds",
    "query_llm_latency_seconds",
    "query_retrieved_chunks",
    "query_citations_count",
    "record_query_request",
    "record_query_guardrail_block",
    "track_query_metrics",
    # Metrics - Ingestion
    "ingestion_requests_total",
    "ingestion_latency_seconds",
    "ingestion_documents_total",
    "ingestion_chunks_created",
    "ingestion_embedding_latency_seconds",
    "record_ingestion_request",
    "record_ingestion_document",
    "track_ingestion_metrics",
    # Metrics - Evaluation
    "eval_runs_total",
    "eval_source_recall",
    "eval_answer_correctness",
    "eval_source_recall_threshold",
    "eval_answer_correctness_threshold",
    "eval_questions_total",
    "eval_latency_seconds",
    "record_eval_run",
    # Metrics - Billing
    "billing_tokens_total",
    "billing_cost_estimated_total",
    "billing_daily_usage",
    "billing_daily_limit",
    "billing_quota_exceeded_total",
    "billing_cost_per_1k_input",
    "billing_cost_per_1k_output",
    "record_billing_tokens",
    "record_billing_cost",
    "record_quota_exceeded",
    # Metrics - Approval
    "approval_requests_total",
    "approval_latency_seconds",
    "record_approval_request",
    # Metrics - System Health
    "db_connection_pool_usage",
    "redis_connection_status",
    "llm_connection_status",
    "vector_store_size",
    "set_db_pool_usage",
    "set_redis_status",
    "set_llm_status",
    "set_vector_store_size",
    # Metrics - HTTP
    "http_requests_total",
    "http_request_duration_seconds",
    "http_requests_in_progress",
    "record_http_request",
    "track_http_metrics",
    # Export
    "get_metrics",
    "get_content_type",
    "registry",
]
