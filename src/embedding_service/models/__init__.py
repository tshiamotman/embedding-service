"""Data models and schemas for embedding service."""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from uuid import uuid4
from .embedding import EmbeddingModel


class ChunkMetadata(BaseModel):
    """Metadata for a document chunk."""
    document_id: str
    chunk_index: int
    source: Optional[str] = None
    page_number: Optional[int] = None
    offset_start: Optional[int] = None
    offset_end: Optional[int] = None
    custom_metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """A single document chunk with text and embedding."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str
    embedding: Optional[List[float]] = None
    metadata: ChunkMetadata
    token_count: Optional[int] = None


class SearchRequest(BaseModel):
    """Request model for semantic search."""
    query: str
    top_k: int = Field(default=5, ge=1, le=100)
    filters: Optional[Dict[str, Any]] = None
    include_text: bool = True
    include_score: bool = True


class SearchResult(BaseModel):
    """Search result with score and metadata."""
    id: str
    text: Optional[str] = None
    score: float
    metadata: ChunkMetadata


class SearchResponse(BaseModel):
    """Response model for search requests."""
    query: str
    results: List[SearchResult]
    total_results: int
    query_time_ms: float


class EmbeddingRequest(BaseModel):
    """Request model for generating embeddings."""
    texts: List[str]
    normalize: bool = True


class EmbeddingResponse(BaseModel):
    """Response model for embedding generation."""
    embeddings: List[List[float]]
    dimensions: int
    model: str


class DocumentIndexRequest(BaseModel):
    """Request to index a document."""
    document_id: str
    content: str
    metadata: Optional[Dict[str, Any]] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None


class DocumentIndexResponse(BaseModel):
    """Response for document indexing."""
    document_id: str
    chunks_created: int
    total_tokens: int
    indexed_at: str


class HealthStatus(BaseModel):
    """Health check status."""
    status: str
    version: str
    services: Dict[str, str]


# Export all classes
__all__ = [
    "EmbeddingModel",
    "ChunkMetadata",
    "DocumentChunk",
    "SearchRequest",
    "SearchResult",
    "SearchResponse",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "DocumentIndexRequest",
    "DocumentIndexResponse",
    "HealthStatus",
]
