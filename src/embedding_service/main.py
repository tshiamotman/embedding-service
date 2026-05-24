"""Main FastAPI application."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app
from src.embedding_service.api import router, set_rag_service
from src.embedding_service.config import settings
from src.embedding_service.rag_service import RAGService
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
    """Startup event - load models on service start."""
    logger.info("Service starting up...")
    
    try:
        logger.info("Loading embedding model and initializing RAG service...")
        rag_service = RAGService()
        
        # Pre-load the embedding model
        logger.info(f"Embedding model: {rag_service.embedding_model.model_name}")
        logger.info(f"Embedding dimension: {rag_service.embedding_model.get_embedding_dimension()}")
        
        # Initialize vector store connection
        health = rag_service.vector_store.health_check()
        if health:
            logger.info("Vector store (MongoDB) is healthy")
        else:
            logger.warning("Vector store health check failed")
        
        # Store in routes module for use by endpoints
        set_rag_service(rag_service)
        
        logger.info("Service startup complete - models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to initialize service on startup: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown event."""
    logger.info("Service shutting down...")
