"""Prometheus metrics for embedding service."""

from prometheus_client import Counter, Histogram, Gauge
import time

# Search metrics
SEARCH_REQUESTS = Counter(
    "rag_search_requests_total",
    "Total search requests",
    ["status"],
)

SEARCH_LATENCY = Histogram(
    "rag_search_duration_seconds",
    "Search latency in seconds",
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0),
)

SEARCH_RESULTS_COUNT = Histogram(
    "rag_search_results_count",
    "Number of search results returned",
    buckets=(1, 5, 10, 20, 50, 100),
)

# Embedding metrics
EMBEDDING_REQUESTS = Counter(
    "rag_embedding_requests_total",
    "Total embedding generation requests",
    ["status"],
)

EMBEDDING_LATENCY = Histogram(
    "rag_embedding_duration_seconds",
    "Embedding generation latency in seconds",
)

EMBEDDINGS_GENERATED = Counter(
    "rag_embeddings_generated_total",
    "Total embeddings generated",
)

# Cache metrics
CACHE_HITS = Counter(
    "rag_cache_hits_total",
    "Cache hits",
)

CACHE_MISSES = Counter(
    "rag_cache_misses_total",
    "Cache misses",
)

# Indexing metrics
DOCUMENTS_INDEXED = Counter(
    "rag_documents_indexed_total",
    "Total documents indexed",
)

CHUNKS_CREATED = Counter(
    "rag_chunks_created_total",
    "Total chunks created",
)

# Active connections
ACTIVE_CONNECTIONS = Gauge(
    "rag_active_connections",
    "Active connections",
)

# Vector DB metrics
VECTOR_DB_QUERIES = Counter(
    "rag_vector_db_queries_total",
    "Total vector database queries",
    ["status"],
)

VECTOR_DB_LATENCY = Histogram(
    "rag_vector_db_query_duration_seconds",
    "Vector database query latency in seconds",
)


class MetricsRecorder:
    """Helper class for recording metrics."""

    @staticmethod
    def record_search(latency_ms: float, results_count: int, status: str = "success"):
        """Record search metrics."""
        SEARCH_REQUESTS.labels(status=status).inc()
        SEARCH_LATENCY.observe(latency_ms / 1000.0)
        SEARCH_RESULTS_COUNT.observe(results_count)

    @staticmethod
    def record_embedding(latency_ms: float, count: int, status: str = "success"):
        """Record embedding generation metrics."""
        EMBEDDING_REQUESTS.labels(status=status).inc()
        EMBEDDING_LATENCY.observe(latency_ms / 1000.0)
        EMBEDDINGS_GENERATED.inc(count)

    @staticmethod
    def record_cache_hit():
        """Record cache hit."""
        CACHE_HITS.inc()

    @staticmethod
    def record_cache_miss():
        """Record cache miss."""
        CACHE_MISSES.inc()

    @staticmethod
    def record_document_indexed(chunk_count: int):
        """Record document indexing."""
        DOCUMENTS_INDEXED.inc()
        CHUNKS_CREATED.inc(chunk_count)

    @staticmethod
    def record_vector_db_query(latency_ms: float, status: str = "success"):
        """Record vector DB query."""
        VECTOR_DB_QUERIES.labels(status=status).inc()
        VECTOR_DB_LATENCY.observe(latency_ms / 1000.0)
