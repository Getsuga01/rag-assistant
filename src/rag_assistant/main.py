"""RAG Document Assistant - FastAPI Application Entry Point.

This module creates and configures the FastAPI application with:
- OpenTelemetry distributed tracing (OTLP export to Tempo/Jaeger)
- Prometheus metrics exposed at /metrics
- Structured logging with trace correlation
- Health checks, RAG query, ingestion, billing, approval, and evaluation endpoints
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from rag_assistant.api import approval, billing, health, ingestion, query
from rag_assistant.api import eval as eval_api
from rag_assistant.core.config import settings
from rag_assistant.observability import (
    get_content_type,
    get_metrics,
    init_tracing,
    record_http_request,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager with observability initialization."""
    # Initialize OpenTelemetry tracing
    init_tracing()

    # Startup
    import structlog

    logger = structlog.get_logger()
    logger.info("starting_rag_assistant", version=settings.app_version)

    yield

    # Shutdown
    logger.info("shutting_down_rag_assistant")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="RAG Document Assistant with LLM Security Controls",
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # HTTP metrics middleware
    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        import time

        start_time = time.perf_counter()
        method = request.method
        # Normalize path for metrics (remove path params)
        path = request.url.path

        # Track in-progress
        from rag_assistant.observability import http_requests_in_progress

        http_requests_in_progress.labels(method=method, endpoint=path).inc()

        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        except Exception as e:
            status_code = getattr(e, "status_code", 500)
            raise
        finally:
            duration = time.perf_counter() - start_time
            http_requests_in_progress.labels(method=method, endpoint=path).dec()
            record_http_request(method, path, status_code, duration)

    # Prometheus metrics endpoint
    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint() -> Response:
        """Prometheus metrics endpoint."""
        return PlainTextResponse(
            content=get_metrics().decode("utf-8"),
            media_type=get_content_type(),
        )

    # Include routers
    app.include_router(health.router, tags=["health"])
    app.include_router(query.router, prefix="/api/v1", tags=["query"])
    app.include_router(ingestion.router, prefix="/api/v1", tags=["ingestion"])
    app.include_router(billing.router, prefix="/api/v1", tags=["billing"])
    app.include_router(approval.router, prefix="/api/v1", tags=["approval"])
    app.include_router(eval_api.router, prefix="/api/v1", tags=["eval"])

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "rag_assistant.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
