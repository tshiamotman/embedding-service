"""README for Embedding Service."""

# Embedding Service - Production-Ready RAG Implementation

A complete, production-ready embedding and Retrieval-Augmented Generation (RAG) service based on the Medium article "The Complete Guide to Embeddings and RAG: From Theory to Production".

## Features

### Core Functionality
- **Semantic Embeddings**: Uses Sentence Transformers (all-MiniLM-L6-v2) for high-quality text embeddings
- **Multiple Chunking Strategies**: 
  - Semantic chunking (preserves sentence boundaries)
  - Token-based chunking (fixed-size with overlap)
  - Hybrid chunking (combines both approaches)
- **Vector Database Integration**: Support for MongoDB with easy extensibility
- **Content Deduplication**: Reduces embedding costs by detecting duplicate content
- **Redis Caching**: Content-aware embedding caching with SHA256 hashing
- **Semantic Search**: Find relevant document chunks by semantic similarity

### Production Features
- **API-First Design**: RESTful FastAPI endpoints
- **Prometheus Metrics**: Track embeddings, searches, cache hits, and more
- **Health Checks**: Built-in service health monitoring
- **Structured Logging**: JSON formatted logs for easy analysis
- **Error Handling**: Comprehensive error management and fallbacks
- **Docker Support**: Ready-to-deploy Docker containers

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Application                      │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  /search          → Query embedding → Vector search         │
│  /embeddings      → Generate embeddings                     │
│  /index           → Chunk & embed documents                 │
│  /documents/{id}  → Delete indexed documents                │
│  /health          → Service health check                    │
│  /metrics         → Prometheus metrics                      │
│                                                               │
├─────────────────────────────────────────────────────────────┤
│                    RAG Service Layer                          │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │ Embeddings   │  │ Chunking     │  │ Vector Store │       │
│  │              │  │              │  │              │       │
│  │ • Generation │  │ • Semantic   │  │ • MongoDB    │       │
│  │ • Caching    │  │ • Token-based│  │ • In-Memory  │       │
│  │ • Metrics    │  │ • Hybrid     │  │ • Extensible │       │
│  └──────────────┘  └──────────────┘  └──────────────┘       │
│                                                               │
│  ┌──────────────┐  ┌──────────────┐                         │
│  │ Redis Cache  │  │ Deduplication│                         │
│  │              │  │              │                         │
│  │ • 24h TTL    │  │ • Content    │                         │
│  │ • Hash-based │  │   hashing    │                         │
│  └──────────────┘  └──────────────┘                         │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

## Installation

### Prerequisites
- Python 3.11+
- Docker & Docker Compose (for local development)

### Local Setup

1. Clone/Download the project
```bash
cd embedding-service
```

2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Download NLTK data
```bash
python -m nltk.downloader punkt
```

5. Configure environment
```bash
cp config/.env.example config/.env
# Edit config/.env with your settings
```

### Docker Setup

```bash
docker-compose up -d
```

This starts:
- **MongoDB** (Vector Database) on port 27017
- **Redis** (Cache) on port 6379
- **Embedding Service** on port 8000
- **Prometheus Metrics** on port 9090

## Usage

### API Endpoints

#### 1. Search for Similar Documents
```bash
curl -X POST "http://localhost:8000/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is photosynthesis?",
    "top_k": 5,
    "include_text": true,
    "include_score": true
  }'
```

#### 2. Generate Embeddings
```bash
curl -X POST "http://localhost:8000/api/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "The dog is running",
      "A canine is jogging"
    ],
    "normalize": true
  }'
```

#### 3. Index a Document
```bash
curl -X POST "http://localhost:8000/api/v1/index" \
  -H "Content-Type: application/json" \
  -d '{
    "document_id": "doc_123",
    "content": "Your document content here...",
    "metadata": {
      "source": "article",
      "page_number": 1
    }
  }'
```

#### 4. Delete Document
```bash
curl -X DELETE "http://localhost:8000/api/v1/documents/doc_123"
```

#### 5. Health Check
```bash
curl "http://localhost:8000/api/v1/health"
```

#### 6. Get Metrics
```bash
curl "http://localhost:8000/metrics"
```

## Configuration

Edit `config/.env` to customize:

```env
# Service
SERVICE_PORT=8000
SERVICE_HOST=0.0.0.0

# Embedding Model
EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_BATCH_SIZE=32

# Vector Database
VECTOR_DB_TYPE=mongo
VECTOR_DB_URI=mongodb://localhost:27017
VECTOR_DB_NAME=embedding_service
VECTOR_DB_COLLECTION=document_chunks

# Redis Cache
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_TTL=86400

# Chunking
MAX_CHUNK_TOKENS=300
CHUNK_OVERLAP_TOKENS=50
CHUNKING_STRATEGY=semantic  # semantic, token_based, hybrid

# Logging
LOG_LEVEL=INFO
LOG_FORMAT=json
```

## Testing

Run integration tests:
```bash
pytest tests/test_integration.py -v
```

## Performance Optimization

### 1. Content Deduplication
Automatically detects and skips duplicate content before embedding generation, reducing costs.

### 2. Embedding Caching
Uses content-hash based caching with Redis:
- Identical content returns cached embeddings
- 24-hour TTL by default
- Transparent to API users

### 3. Batch Processing
Process multiple texts efficiently:
- Configurable batch size
- GPU acceleration support
- Memory-efficient streaming

### 4. Metrics Monitoring
Track performance with Prometheus:
- Search latency and count
- Embedding generation metrics
- Cache hit/miss ratios
- Vector DB query performance

## Architecture Decisions

### 1. Why Store Text Alongside Embeddings
Embeddings are lossy, compressed representations. LLMs need the original text to generate meaningful responses. Embeddings alone cannot be decoded back to text.

### 2. Chunking Strategies
- **Semantic**: Preserves meaning by keeping sentences together
- **Token-Based**: Ensures consistent sizing for optimization
- **Hybrid**: Best of both - semantic awareness with token constraints

### 3. Vector Database Choice
- **MongoDB**: Document-oriented vector storage with operational simplicity
- **In-Memory**: For testing and development
- **Extensible**: Easy to add Milvus, Weaviate, Pinecone support

## Best Practices from the Article

✅ Always store original text or reliable references alongside embeddings
✅ Use consistent tokenization between indexing and querying
✅ Implement proper chunking strategies (300-512 tokens with 50-token overlap)
✅ Cache embeddings for identical content using content hashing
✅ Design for hierarchical retrieval with complex documents
✅ Monitor retrieval quality with proper metrics
✅ Plan for scalability from the beginning
✅ Implement fallback strategies for retrieval failures

❌ Don't try to pass embeddings directly to LLMs
❌ Don't ignore token limits when chunking
❌ Don't use different embedding models for indexing vs querying
❌ Don't overlook hybrid search capabilities
❌ Don't skip monitoring and observability

## Deployment

### Production Considerations

1. **Load Balancing**: Use multiple instances with Redis as session store
2. **Monitoring**: Integrate with Prometheus and Grafana
3. **Backup**: Regular backups of MongoDB vector database
4. **Scaling**: Horizontal scaling with shared Redis and Vector DB
5. **Security**: Use API keys, HTTPS, and proper authentication

### Kubernetes Deployment
See `kubernetes/` directory for production-ready manifests.

## References

Based on: "The Complete Guide to Embeddings and RAG: From Theory to Production" by Sharan Harsoor
https://medium.com/@sharanharsoor/the-complete-guide-to-embeddings-and-rag-from-theory-to-production-758a16d747ac

## License

MIT

## Support

For issues, feature requests, or questions, please open an issue in the repository.
