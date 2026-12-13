"""RAG Document Assistant - FastAPI Application Entry Point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag_assistant.api import approval, billing, health, ingestion, query
from rag_assistant.api import eval as eval_api
from rag_assistant.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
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
