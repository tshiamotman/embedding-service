"""Development utilities and scripts."""

import sys
sys.path.insert(0, "src")

from embedding_service.rag_service import RAGService
from embedding_service.storage import InMemoryVectorStore


def quick_demo():
    """Quick demonstration of the service."""
    print("\n" + "=" * 70)
    print("EMBEDDING SERVICE - QUICK DEMO")
    print("=" * 70)

    # Initialize
    rag = RAGService(vector_store=InMemoryVectorStore())

    # Sample documents
    documents = {
        "doc_biology": (
            "Photosynthesis is the process where plants convert sunlight into "
            "chemical energy stored in glucose. It occurs in chloroplasts and "
            "requires sunlight, water, and carbon dioxide."
        ),
        "doc_ai": (
            "Artificial intelligence is intelligence displayed by machines. "
            "Machine learning allows AI systems to learn from data without "
            "being explicitly programmed."
        ),
        "doc_health": (
            "The mitochondria is often called the powerhouse of the cell because "
            "it generates most of the ATP needed for cellular energy."
        ),
    }

    # Index documents
    print("\n1. INDEXING DOCUMENTS:")
    for doc_id, content in documents.items():
        result = rag.index_document(doc_id, content)
        print(f"   ✓ {doc_id}: {result['chunks_created']} chunks")

    # Search queries
    print("\n2. SEMANTIC SEARCH EXAMPLES:")
    queries = [
        "How do plants generate energy?",
        "What is machine learning?",
        "What produces ATP in cells?",
    ]

    for query in queries:
        print(f"\n   Query: \"{query}\"")
        results = rag.search(query, top_k=2)
        for i, result in enumerate(results, 1):
            print(f"   [{i}] {result.metadata.document_id} (score: {result.score:.3f})")
            print(f"       {result.text[:60]}...")

    # Embedding info
    print("\n3. EMBEDDING INFO:")
    model_info = rag.embedding_model
    print(f"   Model: {model_info.model_name}")
    print(f"   Dimension: {model_info.get_embedding_dimension()}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    quick_demo()
