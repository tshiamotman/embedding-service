"""Performance benchmarking script for embedding service."""

import sys
sys.path.insert(0, "src")

import time
from embedding_service.rag_service import RAGService
from embedding_service.storage import InMemoryVectorStore


def benchmark_embedding_generation():
    """Benchmark embedding generation performance."""
    print("\n" + "=" * 60)
    print("BENCHMARK: Embedding Generation")
    print("=" * 60)

    rag_service = RAGService(vector_store=InMemoryVectorStore())

    texts = [
        "Photosynthesis is the process by which plants convert sunlight into energy.",
        "The mitochondria is the powerhouse of the cell.",
        "Machine learning enables computers to learn from data.",
        "Quantum computing uses quantum bits or qubits.",
        "Neural networks are inspired by biological neurons.",
    ] * 20  # 100 texts

    start = time.time()
    embeddings, dup_count = rag_service.embed_texts(texts, deduplicate=False)
    elapsed = time.time() - start

    print(f"Texts processed: {len(texts)}")
    print(f"Embeddings generated: {len(embeddings)}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Speed: {len(texts) / elapsed:.1f} texts/sec")


def benchmark_indexing():
    """Benchmark document indexing."""
    print("\n" + "=" * 60)
    print("BENCHMARK: Document Indexing")
    print("=" * 60)

    rag_service = RAGService(vector_store=InMemoryVectorStore())

    document_content = """
    Artificial Intelligence (AI) is transforming every industry. 
    Machine learning is a subset of AI that enables systems to learn and improve from experience.
    Deep learning uses neural networks with multiple layers to process data.
    Natural language processing (NLP) helps computers understand human language.
    Computer vision enables machines to interpret visual information.
    """ * 20  # Long document

    start = time.time()
    result = rag_service.index_document(
        document_id="benchmark_doc",
        content=document_content,
    )
    elapsed = time.time() - start

    print(f"Document size: {len(document_content)} characters")
    print(f"Chunks created: {result['chunks_created']}")
    print(f"Total tokens: {result['total_tokens']}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Tokens/sec: {result['total_tokens'] / elapsed:.0f}")


def benchmark_search():
    """Benchmark semantic search."""
    print("\n" + "=" * 60)
    print("BENCHMARK: Semantic Search")
    print("=" * 60)

    rag_service = RAGService(vector_store=InMemoryVectorStore())

    # Index documents
    docs = [
        "Photosynthesis converts sunlight into chemical energy.",
        "Cellular respiration breaks down glucose for ATP.",
        "DNA carries genetic instructions for life.",
        "Proteins perform most cellular functions.",
        "Enzymes catalyze biochemical reactions.",
    ]

    for i, doc in enumerate(docs):
        rag_service.index_document(f"doc_{i}", doc)

    # Benchmark search
    queries = [
        "How do plants get energy?",
        "What produces ATP in cells?",
        "What carries genetic information?",
    ]

    times = []
    for query in queries:
        start = time.time()
        results = rag_service.search(query, top_k=3)
        elapsed = time.time() - start
        times.append(elapsed)
        print(f"Query: '{query}'")
        print(f"  Results: {len(results)}, Time: {elapsed*1000:.1f}ms")

    avg_time = sum(times) / len(times)
    print(f"\nAverage search time: {avg_time*1000:.1f}ms")


def benchmark_caching():
    """Benchmark caching impact."""
    print("\n" + "=" * 60)
    print("BENCHMARK: Caching Impact")
    print("=" * 60)

    rag_service = RAGService(vector_store=InMemoryVectorStore())
    text = "The mitochondria is the powerhouse of the cell"

    # First call (cache miss)
    start = time.time()
    emb1 = rag_service.embed_text(text, use_cache=True)
    time_first = time.time() - start

    # Second call (cache hit)
    start = time.time()
    emb2 = rag_service.embed_text(text, use_cache=True)
    time_cached = time.time() - start

    cache_stats = rag_service.cache.get_cache_stats()

    print(f"First call (cache miss): {time_first*1000:.2f}ms")
    print(f"Second call (cache hit): {time_cached*1000:.4f}ms")
    print(f"Speedup: {time_first/time_cached:.0f}x faster")
    print(f"Cache connected: {cache_stats['connected']}")


def benchmark_chunking():
    """Benchmark different chunking strategies."""
    print("\n" + "=" * 60)
    print("BENCHMARK: Chunking Strategies")
    print("=" * 60)

    document = """
    Artificial Intelligence encompasses a wide range of technologies and approaches.
    Machine learning is the dominant paradigm in modern AI development.
    Deep learning has revolutionized computer vision and natural language processing.
    Reinforcement learning trains agents through trial and error.
    Transfer learning reuses knowledge from one task for another.
    Few-shot learning enables learning from minimal examples.
    Meta-learning learns how to learn efficiently.
    """ * 10

    strategies = ["semantic", "token_based", "hybrid"]

    for strategy in strategies:
        from embedding_service.chunking import DocumentChunker
        chunker = DocumentChunker.create(strategy=strategy)

        start = time.time()
        chunks = chunker.chunk(document)
        elapsed = time.time() - start

        print(f"\n{strategy.upper()}:")
        print(f"  Chunks: {len(chunks)}")
        print(f"  Time: {elapsed*1000:.2f}ms")
        print(f"  Sample: {chunks[0][:50]}...")


if __name__ == "__main__":
    print("\nEmbedding Service - Performance Benchmarks")

    benchmark_embedding_generation()
    benchmark_indexing()
    benchmark_search()
    benchmark_caching()
    benchmark_chunking()

    print("\n" + "=" * 60)
    print("Benchmarks completed!")
    print("=" * 60)
