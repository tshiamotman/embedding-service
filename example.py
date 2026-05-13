"""Example usage of the embedding service."""

import sys
sys.path.insert(0, "src")

from embedding_service.rag_service import RAGService
from embedding_service.storage import InMemoryVectorStore


def main():
    """Demonstrate embedding service usage."""
    print("=" * 60)
    print("Embedding Service - RAG Example")
    print("=" * 60)

    # Initialize service with in-memory store
    print("\n1. Initializing RAG service...")
    vector_store = InMemoryVectorStore()
    rag_service = RAGService(vector_store=vector_store)

    # Check health
    print("\n2. Service health check...")
    health = rag_service.health_check()
    print(f"   Status: {health['status']}")
    print(f"   Model: {health['embedding_model']}")
    print(f"   Dimension: {health['embedding_dimension']}")

    # Index sample documents
    print("\n3. Indexing documents...")
    documents = [
        {
            "id": "doc_1",
            "content": (
                "Photosynthesis is the process by which plants convert sunlight "
                "into energy. It occurs in the chloroplasts of plant cells. "
                "Chlorophyll absorbs light energy which powers the synthesis of "
                "glucose from carbon dioxide and water."
            ),
            "metadata": {"source": "biology_textbook", "chapter": 3},
        },
        {
            "id": "doc_2",
            "content": (
                "The mitochondria is the powerhouse of the cell. "
                "It produces ATP through cellular respiration. "
                "Mitochondria have two membranes and contain their own DNA."
            ),
            "metadata": {"source": "biology_textbook", "chapter": 4},
        },
        {
            "id": "doc_3",
            "content": (
                "Machine learning is a subset of artificial intelligence. "
                "It enables computers to learn from data without being explicitly programmed. "
                "Common algorithms include decision trees, neural networks, and support vectors."
            ),
            "metadata": {"source": "ai_guide", "chapter": 1},
        },
    ]

    for doc in documents:
        result = rag_service.index_document(
            document_id=doc["id"],
            content=doc["content"],
            metadata=doc["metadata"],
        )
        print(f"   Indexed {doc['id']}: {result['chunks_created']} chunks, "
              f"{result['total_tokens']} tokens")

    # Perform searches
    print("\n4. Semantic search examples...")
    queries = [
        "What is the process of energy production in cells?",
        "How do plants get energy from the sun?",
        "What is machine learning?",
    ]

    for query in queries:
        print(f"\n   Query: '{query}'")
        results = rag_service.search(query, top_k=2, include_score=True)
        for i, result in enumerate(results, 1):
            print(f"   [{i}] Score: {result.score:.3f} | "
                  f"Source: {result.metadata.source}")
            print(f"       {result.text[:80]}...")

    # Test caching
    print("\n5. Testing embedding cache...")
    text = "The mitochondria is the powerhouse of the cell"
    emb1 = rag_service.embed_text(text, use_cache=True)
    emb2 = rag_service.embed_text(text, use_cache=True)
    print(f"   Embeddings identical (from cache): {emb1 == emb2}")

    # Get cache stats
    cache_stats = rag_service.cache.get_cache_stats()
    print(f"   Cache connected: {cache_stats['connected']}")

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
