"""API endpoints for embedding service."""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import Optional
import time
from datetime import datetime
from src.embedding_service.models import (
    SearchRequest,
    SearchResponse,
    SearchResult,
    EmbeddingRequest,
    EmbeddingResponse,
    DocumentIndexRequest,
    DocumentIndexResponse,
    HealthStatus,
)
from src.embedding_service.rag_service import RAGService
from src.embedding_service.utils import MetricsRecorder, get_logger
from prometheus_client import generate_latest

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1", tags=["embedding"])

# Global RAG service instance
_rag_service: Optional[RAGService] = None


def set_rag_service(service: RAGService) -> None:
    """Set the RAG service instance (called during startup)."""
    global _rag_service
    _rag_service = service
    logger.info("RAG service set for API endpoints")


def get_rag_service() -> RAGService:
    """Get RAG service instance."""
    global _rag_service
    if _rag_service is None:
        raise RuntimeError(
            "RAG service not initialized. Ensure startup event completed successfully."
        )
    return _rag_service


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """Search for similar document chunks."""
    try:
        rag_service = get_rag_service()
        start_time = time.time()

        results = rag_service.search(
            query=request.query,
            top_k=request.top_k,
            include_text=request.include_text,
            include_score=request.include_score,
        )

        query_time_ms = (time.time() - start_time) * 1000

        return SearchResponse(
            query=request.query,
            results=results,
            total_results=len(results),
            query_time_ms=query_time_ms,
        )
    except Exception as e:
        logger.error(f"Search error: {e}")
        MetricsRecorder.record_search(0, 0, status="error")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/embeddings", response_model=EmbeddingResponse)
async def generate_embeddings(request: EmbeddingRequest):
    """Generate embeddings for texts."""
    try:
        rag_service = get_rag_service()

        embeddings, _ = rag_service.embed_texts(
            request.texts, deduplicate=False
        )

        return EmbeddingResponse(
            embeddings=embeddings,
            dimensions=rag_service.embedding_model.get_embedding_dimension(),
            model=rag_service.embedding_model.model_name,
        )
    except Exception as e:
        logger.error(f"Embedding error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/index", response_model=DocumentIndexResponse)
async def index_document(request: DocumentIndexRequest):
    """Index a document for search."""
    try:
        rag_service = get_rag_service()

        result = rag_service.index_document(
            document_id=request.document_id,
            content=request.content,
            metadata=request.metadata,
            chunk_size=request.chunk_size,
        )

        return DocumentIndexResponse(
            document_id=result["document_id"],
            chunks_created=result["chunks_created"],
            total_tokens=result["total_tokens"],
            indexed_at=result["indexed_at"],
        )
    except Exception as e:
        logger.error(f"Indexing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """Delete a document from the index."""
    try:
        rag_service = get_rag_service()
        success = rag_service.delete_document(document_id)

        if success:
            return {"status": "success", "document_id": document_id}
        else:
            raise HTTPException(status_code=404, detail="Document not found")
    except Exception as e:
        logger.error(f"Deletion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthStatus)
async def health_check():
    """Check service health."""
    try:
        rag_service = get_rag_service()
        health = rag_service.health_check()

        return HealthStatus(
            status=health["status"],
            version="1.0.0",
            services={
                "embedding_model": health["embedding_model"],
                "vector_store": health["vector_store"],
            },
        )
    except Exception as e:
        logger.error(f"Health check error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/metrics")
async def get_metrics():
    """Get Prometheus metrics."""
    return generate_latest()
