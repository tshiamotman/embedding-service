"""Core RAG service implementation."""

import time
from typing import List, Optional, Dict, Any
from datetime import datetime
from src.embedding_service.models import DocumentChunk, ChunkMetadata, SearchResult
from src.embedding_service.models.embedding import EmbeddingModel
from src.embedding_service.chunking import DocumentChunker
from src.embedding_service.storage import VectorStore, InMemoryVectorStore, MongoDBVectorStore
from src.embedding_service.utils import ContentHashCache, MetricsRecorder, ContentDeduplicator, get_logger
from src.embedding_service.config import settings
from src.embedding_service.chunking import TokenCounter

logger = get_logger(__name__)


class RAGService:
    """Main RAG service orchestrating embeddings and retrieval."""

    def __init__(self, vector_store: Optional[VectorStore] = None):
        """Initialize RAG service."""
        self.embedding_model = EmbeddingModel()
        self.chunker = DocumentChunker.create()

        # Initialize vector store
        if vector_store:
            self.vector_store = vector_store
        else:
            try:
                self.vector_store = MongoDBVectorStore(
                    host=settings.mongo_host,
                    port=settings.mongo_port,
                    db_name=settings.mongo_db,
                    collection_name=settings.mongo_collection,
                    username=settings.mongo_username,
                    password=settings.mongo_password,
                )
            except Exception as e:
                logger.warning(f"Failed to initialize MongoDB: {e}. Using in-memory store")
                self.vector_store = InMemoryVectorStore()

        # Initialize cache
        self.cache = ContentHashCache(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password,
            ttl=settings.embedding_cache_ttl,
        )

        logger.info("RAG Service initialized successfully")

    def embed_text(self, text: str, use_cache: bool = True) -> Optional[List[float]]:
        """Generate embedding for text with caching."""
        if use_cache:
            cached = self.cache.get_embedding(text)
            if cached:
                MetricsRecorder.record_cache_hit()
                return cached
            MetricsRecorder.record_cache_miss()

        start_time = time.time()
        embedding = self.embedding_model.embed_text(text).tolist()
        latency_ms = (time.time() - start_time) * 1000

        if use_cache:
            self.cache.set_embedding(text, embedding)

        MetricsRecorder.record_embedding(latency_ms, 1)
        return embedding

    def embed_texts(
        self,
        texts: List[str],
        use_cache: bool = True,
        deduplicate: bool = True,
    ) -> tuple:
        """Generate embeddings for multiple texts."""
        start_time = time.time()

        # Deduplication
        unique_texts = texts
        duplicate_count = 0
        if deduplicate:
            unique_texts, duplicate_count, _ = ContentDeduplicator.deduplicate_chunks(
                texts
            )
            if duplicate_count > 0:
                logger.info(f"Removed {duplicate_count} duplicate texts")

        embeddings = []
        for text in unique_texts:
            emb = self.embed_text(text, use_cache=use_cache)
            if emb:
                embeddings.append(emb)

        latency_ms = (time.time() - start_time) * 1000
        MetricsRecorder.record_embedding(latency_ms, len(unique_texts))

        return embeddings, duplicate_count

    def chunk_document(
        self,
        content: str,
        chunk_size: Optional[int] = None,
        strategy: Optional[str] = None,
    ) -> List[str]:
        """Chunk document content."""
        chunker = DocumentChunker.create(
            strategy=strategy,
            chunk_size=chunk_size,
        )
        return chunker.chunk(content)

    def index_document(
        self,
        document_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        chunk_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Index a document with embeddings."""
        start_time = time.time()

        # Chunk document
        chunks_text = self.chunk_document(content, chunk_size)
        logger.info(f"Document {document_id}: created {len(chunks_text)} chunks")

        # Generate embeddings
        embeddings, duplicate_count = self.embed_texts(
            chunks_text, deduplicate=True
        )

        # Create document chunks
        document_chunks: List[DocumentChunk] = []
        total_tokens = 0

        for i, (chunk_text, embedding) in enumerate(zip(chunks_text, embeddings)):
            chunk_metadata = ChunkMetadata(
                document_id=document_id,
                chunk_index=i,
                source=metadata.get("source") if metadata else None,
                page_number=metadata.get("page_number") if metadata else None,
                custom_metadata=metadata or {},
            )

            token_counter = TokenCounter()
            token_count = token_counter.count_tokens(chunk_text)
            total_tokens += token_count

            chunk = DocumentChunk(
                text=chunk_text,
                embedding=embedding,
                metadata=chunk_metadata,
                token_count=token_count,
            )
            document_chunks.append(chunk)

        # Store in vector database
        self.vector_store.add_chunks(document_chunks)
        MetricsRecorder.record_document_indexed(len(document_chunks))

        latency_ms = (time.time() - start_time) * 1000

        result = {
            "document_id": document_id,
            "chunks_created": len(document_chunks),
            "total_tokens": total_tokens,
            "duplicates_removed": duplicate_count,
            "indexed_at": datetime.utcnow().isoformat(),
            "latency_ms": latency_ms,
        }

        logger.info(f"Document indexed: {result}")
        return result

    def search(
        self,
        query: str,
        top_k: int = 5,
        include_text: bool = True,
        include_score: bool = True,
    ) -> List[SearchResult]:
        """Search for relevant document chunks."""
        start_time = time.time()

        # Generate query embedding
        query_embedding = self.embed_text(query, use_cache=True)
        if not query_embedding:
            logger.error("Failed to generate query embedding")
            return []

        # Search vector store
        results = self.vector_store.search(query_embedding, top_k=top_k)

        # Convert to SearchResult objects
        search_results = []
        for result in results:
            search_result = SearchResult(
                id=result["id"],
                text=result["text"] if include_text else None,
                score=result["score"] if include_score else 0.0,
                metadata=ChunkMetadata(
                    document_id=result["metadata"]["document_id"],
                    chunk_index=result["metadata"]["chunk_index"],
                    source=result["metadata"].get("source"),
                    page_number=result["metadata"].get("page_number"),
                ),
            )
            search_results.append(search_result)

        latency_ms = (time.time() - start_time) * 1000
        MetricsRecorder.record_search(latency_ms, len(search_results))

        logger.info(f"Search for '{query}': found {len(search_results)} results in {latency_ms}ms")
        return search_results

    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document."""
        return self.vector_store.delete_document(document_id)

    def health_check(self) -> Dict[str, Any]:
        """Check service health."""
        return {
            "status": "healthy" if self.vector_store.health_check() else "unhealthy",
            "embedding_model": self.embedding_model.model_name,
            "embedding_dimension": self.embedding_model.get_embedding_dimension(),
            "vector_store": settings.vector_db_type,
            "cache_stats": self.cache.get_cache_stats(),
        }
