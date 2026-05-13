"""Main FastAPI application."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app
from src.embedding_service.api import router
from src.embedding_service.config import settings
from src.embedding_service.utils import get_logger

logger = get_logger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Embedding Service",
    description="Production-ready RAG embedding service",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router)

# Metrics endpoint
if settings.enable_metrics:
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

logger.info("FastAPI application initialized")


@app.on_event("startup")
async def startup_event():
    """Startup event."""
    logger.info("Service starting up...")


@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown event."""
    logger.info("Service shutting down...")
