"""Project structure and setup information."""

# Embedding Service - Complete Structure

## Directory Layout

```
embedding-service/
├── src/
│   └── embedding_service/
│       ├── __init__.py                 # Package initialization
│       ├── config.py                   # Configuration management
│       ├── main.py                     # FastAPI application
│       ├── rag_service.py              # Core RAG service
│       │
│       ├── models/
│       │   ├── __init__.py             # Data models and schemas
│       │   └── embedding.py            # Embedding model management
│       │
│       ├── chunking/
│       │   ├── __init__.py
│       │   └── chunker.py              # Document chunking strategies
│       │
│       ├── storage/
│       │   ├── __init__.py
│       │   └── vector_store.py         # Vector database abstraction
│       │
│       ├── api/
│       │   ├── __init__.py
│       │   └── routes.py               # FastAPI endpoints
│       │
│       └── utils/
│           ├── __init__.py
│           ├── logger.py               # Structured logging
│           ├── cache.py                # Redis caching
│           ├── metrics.py              # Prometheus metrics
│           └── deduplication.py        # Content deduplication
│
├── config/
│   └── .env.example                    # Configuration template
│
├── tests/
│   └── test_integration.py             # Integration tests
│
├── requirements.txt                    # Python dependencies
├── Dockerfile                          # Docker image
├── docker-compose.yml                  # Local development setup
├── README.md                           # Documentation
├── main.py                             # Entry point
└── example.py                          # Example usage

```

## Key Features by Directory

### `models/`
- **DocumentChunk**: Represents a document chunk with embedding
- **SearchRequest/Response**: API request/response models
- **EmbeddingModel**: Manages Sentence Transformer loading and inference

### `chunking/`
- **TokenCounter**: Counts tokens using HuggingFace tokenizer
- **FixedSizeChunker**: Fixed token-size with overlap
- **SemanticChunker**: Semantic boundary-aware chunking
- **HybridChunker**: Combines both strategies

### `storage/`
- **VectorStore**: Abstract interface for vector databases
- **MongoVectorStore**: Production-ready MongoDB integration
- **InMemoryVectorStore**: Testing/development store

### `utils/`
- **ContentHashCache**: Redis-based embedding cache
- **MetricsRecorder**: Prometheus metrics tracking
- **ContentDeduplicator**: Duplicate detection
- **get_logger()**: JSON structured logging

### `api/`
- **POST /search**: Semantic search endpoint
- **POST /embeddings**: Generate embeddings
- **POST /index**: Index documents
- **DELETE /documents/{id}**: Delete documents
- **GET /health**: Health check
- **GET /metrics**: Prometheus metrics

## Getting Started

### 1. Local Development (No Docker)
```bash
# Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader punkt

# Configure environment
cp config/.env.example config/.env

# Start Redis (requires separate installation)
# redis-server

# Run service
python main.py
```

### 2. Docker Development
```bash
docker-compose up -d
```

### 3. Run Example
```bash
python example.py
```

### 4. Run Tests
```bash
pytest tests/test_integration.py -v
```

## API Quick Reference

### Search
```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What is photosynthesis?", "top_k": 5}'
```

### Index Document
```bash
curl -X POST http://localhost:8000/api/v1/index \
  -H "Content-Type: application/json" \
  -d '{
    "document_id": "doc_1",
    "content": "Your content here...",
    "metadata": {"source": "article"}
  }'
```

### Generate Embeddings
```bash
curl -X POST http://localhost:8000/api/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"texts": ["text1", "text2"]}'
```

## Configuration Options

All settings in `src/embedding_service/config.py` can be overridden via environment variables:

- `SERVICE_PORT` (default: 8000)
- `EMBEDDING_MODEL` (default: all-MiniLM-L6-v2)
- `VECTOR_DB_TYPE` (default: mongo)
- `VECTOR_DB_URI` (default: mongodb://localhost:27017)
- `REDIS_HOST` (default: localhost)
- `CHUNKING_STRATEGY` (default: semantic)
- `MAX_CHUNK_TOKENS` (default: 300)

## Performance Tips

1. **Batch Processing**: Send multiple documents at once to embedding endpoint
2. **Caching**: Enable Redis for 24-hour embedding cache
3. **Chunking**: Use semantic chunking for better retrieval quality
4. **Metrics**: Monitor latencies and cache hits
5. **Deduplication**: Automatically reduces redundant embeddings

## Production Checklist

- [ ] Configure production `.env` file
- [ ] Set up persistent Redis
- [ ] Set up MongoDB with persistence
- [ ] Configure CORS appropriately
- [ ] Set up monitoring and alerting
- [ ] Configure logging aggregation
- [ ] Set up backup strategy
- [ ] Load test the deployment
- [ ] Document any customizations
- [ ] Plan scaling strategy
"""

print(__doc__)
