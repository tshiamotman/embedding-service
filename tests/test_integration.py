"""Integration tests for embedding service."""

import pytest
from embedding_service.models import DocumentChunk, ChunkMetadata
from embedding_service.models.embedding import EmbeddingModel
from embedding_service.chunking import DocumentChunker
from embedding_service.storage import InMemoryVectorStore
from embedding_service.rag_service import RAGService


@pytest.fixture
def rag_service():
    """Create RAG service with in-memory store for testing."""
    vector_store = InMemoryVectorStore()
    return RAGService(vector_store=vector_store)


class TestEmbedding:
    """Test embedding functionality."""

    def test_embed_text(self, rag_service):
        """Test single text embedding."""
        text = "The mitochondria is the powerhouse of the cell"
        embedding = rag_service.embed_text(text, use_cache=False)
        assert embedding is not None
        assert len(embedding) == 384  # all-MiniLM-L6-v2 dimension

    def test_embed_texts(self, rag_service):
        """Test multiple text embedding."""
        texts = [
            "The dog is running",
            "A canine is jogging",
            "The car is broken",
        ]
        embeddings, dup_count = rag_service.embed_texts(texts, deduplicate=False)
        assert len(embeddings) == 3
        assert dup_count == 0


class TestChunking:
    """Test document chunking."""

    def test_semantic_chunking(self):
        """Test semantic chunking strategy."""
        chunker = DocumentChunker.create(strategy="semantic")
        text = (
            "The first sentence. The second sentence. "
            "The third sentence. The fourth sentence."
        )
        chunks = chunker.chunk(text)
        assert len(chunks) > 0
        assert all(isinstance(c, str) for c in chunks)

    def test_fixed_size_chunking(self):
        """Test fixed-size chunking."""
        chunker = DocumentChunker.create(strategy="token_based")
        text = "word " * 100  # Create a long text
        chunks = chunker.chunk(text)
        assert len(chunks) > 0

    def test_hybrid_chunking(self):
        """Test hybrid chunking."""
        chunker = DocumentChunker.create(strategy="hybrid")
        text = (
            "Sentence one. Sentence two. Sentence three. "
            "Sentence four. Sentence five."
        )
        chunks = chunker.chunk(text)
        assert len(chunks) > 0


class TestIndexing:
    """Test document indexing."""

    def test_index_document(self, rag_service):
        """Test document indexing."""
        result = rag_service.index_document(
            document_id="test_doc_1",
            content="The dog is running in the park. The dog loves to play.",
            metadata={"source": "test", "page_number": 1},
        )
        assert result["document_id"] == "test_doc_1"
        assert result["chunks_created"] > 0
        assert result["total_tokens"] > 0


class TestSearch:
    """Test search functionality."""

    def test_search(self, rag_service):
        """Test semantic search."""
        # Index a document first
        rag_service.index_document(
            document_id="test_doc",
            content=(
                "The dog is running in the park. "
                "The cat is sleeping on the couch. "
                "The bird is flying in the sky."
            ),
        )

        # Search
        results = rag_service.search("What is the dog doing?", top_k=3)
        assert len(results) > 0
        assert results[0].metadata.document_id == "test_doc"


class TestCaching:
    """Test caching functionality."""

    def test_embedding_cache(self, rag_service):
        """Test embedding cache."""
        text = "Test caching"

        # First call - should cache miss
        embedding1 = rag_service.embed_text(text, use_cache=True)

        # Second call - should cache hit
        embedding2 = rag_service.embed_text(text, use_cache=True)

        assert embedding1 == embedding2


class TestHealthCheck:
    """Test health checks."""

    def test_health_check(self, rag_service):
        """Test service health check."""
        health = rag_service.health_check()
        assert health["status"] in ["healthy", "unhealthy"]
        assert "embedding_model" in health
        assert "vector_store" in health
