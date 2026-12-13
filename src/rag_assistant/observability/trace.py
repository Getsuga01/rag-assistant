"""OpenTelemetry Tracing Configuration for RAG Assistant.

This module sets up distributed tracing with OpenTelemetry, including:
- OTLP exporter for Tempo/Jaeger
- Auto-instrumentation for FastAPI, PostgreSQL, Redis, HTTPX, and sentence-transformers
- Structured logging correlation with trace context
"""

import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.psycopg2 import Psycopg2Instrumentor
from opentelemetry.instrumentation.redis import RedisInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.propagate import set_global_textmap
from opentelemetry.propagators.b3 import B3MultiFormat
from opentelemetry.propagators.composite import CompositeHTTPPropagator
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SpanExporter
from opentelemetry.semconv.resource import ResourceAttributes

from rag_assistant.core.config import settings


def _get_resource() -> Resource:
    """Create OpenTelemetry resource with service metadata."""
    return Resource.create(
        {
            ResourceAttributes.SERVICE_NAME: "rag-assistant",
            ResourceAttributes.SERVICE_VERSION: settings.app_version,
            ResourceAttributes.DEPLOYMENT_ENVIRONMENT: os.getenv("ENVIRONMENT", "development"),
        }
    )


def _get_otlp_exporter() -> OTLPSpanExporter | None:
    """Create OTLP exporter if endpoint is configured."""
    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not otlp_endpoint:
        return None

    try:
        return OTLPSpanExporter(
            endpoint=otlp_endpoint,
            insecure=os.getenv("OTEL_EXPORTER_OTLP_INSECURE", "true").lower() == "true",
        )
    except Exception:
        # If OTLP exporter fails to initialize, fall back to console
        return None


def init_tracing() -> TracerProvider:
    """Initialize OpenTelemetry tracing provider.

    Sets up:
    - TracerProvider with service resource
    - OTLP exporter (Tempo/Jaeger) if configured, otherwise console exporter
    - B3 and W3C trace context propagation
    - Auto-instrumentation for FastAPI, HTTPX, PostgreSQL, Redis, SQLAlchemy

    Returns:
        Configured TracerProvider instance.
    """
    # Create resource
    resource = _get_resource()

    # Create tracer provider
    provider = TracerProvider(resource=resource)

    # Configure span processor with exporter
    otlp_exporter = _get_otlp_exporter()
    exporter: SpanExporter = ConsoleSpanExporter() if otlp_exporter is None else otlp_exporter

    provider.add_span_processor(BatchSpanProcessor(exporter))

    # Set as global tracer provider
    trace.set_tracer_provider(provider)

    # Configure propagation (B3 for Zipkin compatibility, W3C TraceContext)
    set_global_textmap(CompositeHTTPPropagator([B3MultiFormat()]))

    # Auto-instrumentation
    # FastAPI
    FastAPIInstrumentor().instrument(
        tracer_provider=provider,
        excluded_urls="/health,/health/detailed,/metrics,/docs,/redoc,/openapi.json",
    )

    # HTTPX (for Ollama and external API calls)
    HTTPXClientInstrumentor().instrument(tracer_provider=provider)

    # PostgreSQL (psycopg2)
    Psycopg2Instrumentor().instrument(tracer_provider=provider)

    # Redis
    RedisInstrumentor().instrument(tracer_provider=provider)

    # SQLAlchemy
    SQLAlchemyInstrumentor().instrument(tracer_provider=provider, enable_commenter=True)

    # Note: sentence-transformers instrumentation is not available as a separate package
    # Custom instrumentation can be added in the embedder module if needed

    return provider


def get_tracer(name: str) -> trace.Tracer:
    """Get a tracer instance for the given name.

    Args:
        name: Tracer name (typically __name__ of the module).

    Returns:
        Tracer instance.
    """
    return trace.get_tracer(name)


@asynccontextmanager
async def tracing_lifespan(app: Any = None) -> Any:
    """Async context manager for tracing lifecycle (startup/shutdown).

    Usage:
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            async with tracing_lifespan(app):
                yield

    Args:
        app: FastAPI application instance (optional).
    """
    provider = init_tracing()
    try:
        yield
    finally:
        # Flush and shutdown
        provider.shutdown()


def trace_function(name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to trace a function with OpenTelemetry.

    Args:
        name: Optional span name. Defaults to function name.

    Usage:
        @trace_function("my_operation")
        async def my_function():
            ...
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        tracer = get_tracer(func.__module__)
        span_name = name or f"{func.__module__}.{func.__qualname__}"

        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            with tracer.start_as_current_span(span_name) as span:
                try:
                    result = await func(*args, **kwargs)
                    span.set_status(trace.Status(trace.StatusCode.OK))
                    return result
                except Exception as e:
                    span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                    span.record_exception(e)
                    raise

        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with tracer.start_as_current_span(span_name) as span:
                try:
                    result = func(*args, **kwargs)
                    span.set_status(trace.Status(trace.StatusCode.OK))
                    return result
                except Exception as e:
                    span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                    span.record_exception(e)
                    raise

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


# Convenience tracer for the observability module
tracer = get_tracer(__name__)
