# Embedding Service

Complete, production-ready embedding and Retrieval-Augmented Generation (RAG) service based on the Medium article "The Complete Guide to Embeddings and RAG: From Theory to Production" by Sharan Harsoor.

## 🎯 Quick Start

### Docker (Recommended)
```bash
docker-compose up -d
# Service: http://localhost:8000
# Docs: http://localhost:8000/docs
```

### Local Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader punkt
python main.py
```

## 🚀 Features

✅ **Semantic Search**: Find similar documents using embeddings  
✅ **Multiple Chunking**: Semantic, token-based, and hybrid strategies  
✅ **Caching**: Redis-based embedding cache with content deduplication  
✅ **Vector DB**: MongoDB integration (extensible to other DBs)  
✅ **FastAPI**: Production-ready REST API  
✅ **Metrics**: Prometheus monitoring built-in  
✅ **Logging**: Structured JSON logging  
✅ **Tests**: Comprehensive integration tests  

## 📊 Architecture

```
FastAPI App
    ↓
RAG Service (Orchestrator)
    ├── Embedding Model (Sentence Transformers)
    ├── Document Chunker (Semantic/Token/Hybrid)
    ├── Vector Store (MongoDB)
    ├── Redis Cache
    └── Content Deduplicator
```

## 📚 API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/api/v1/search` | Semantic search |
| POST | `/api/v1/embeddings` | Generate embeddings |
| POST | `/api/v1/index` | Index documents |
| DELETE | `/api/v1/documents/{id}` | Delete document |
| GET | `/api/v1/health` | Health check |
| GET | `/metrics` | Prometheus metrics |

## 💡 Example Usage

```python
from client import EmbeddingServiceClient

client = EmbeddingServiceClient()

# Index a document
client.index_document(
    document_id="doc_1",
    content="Photosynthesis is the process by which plants convert sunlight into energy..."
)

# Search
results = client.search("How do plants generate energy?")
for result in results:
    print(f"Score: {result.score}, Document: {result.document_id}")
```

## 📖 Documentation

- **README.md**: Complete documentation
- **QUICKSTART.md**: Quick reference guide
- **STRUCTURE.md**: Project structure and setup
- **example.py**: Working example
- **benchmark.py**: Performance benchmarks
- **client.py**: Python client library

## 🔧 Configuration

Create `config/.env`:
```env
SERVICE_PORT=8000
EMBEDDING_MODEL=all-MiniLM-L6-v2
VECTOR_DB_TYPE=mongo
VECTOR_DB_URI=mongodb://localhost:27017
REDIS_HOST=localhost
CHUNKING_STRATEGY=semantic
MAX_CHUNK_TOKENS=300
```

## 🧪 Testing

```bash
# Run integration tests
pytest tests/test_integration.py -v

# Run benchmarks
python benchmark.py

# Run example
python example.py

# Quick demo
python dev_utils.py
```

## 📈 Performance Features

1. **Content Deduplication**: Detects and skips duplicates
2. **Embedding Caching**: SHA256-based cache with Redis
3. **Batch Processing**: Efficient multi-text embedding
4. **Metrics**: Track latencies and cache hit ratios
5. **GPU Support**: CUDA acceleration when available

## 🏗️ Architecture Highlights

### Chunking Strategies
- **Semantic**: Preserves sentence boundaries
- **Token-Based**: Fixed size with overlap
- **Hybrid**: Combines both approaches

### Storage Options
- **MongoDB**: Production vector database
- **In-Memory**: Testing and development

### Key Concepts from Article
✅ Store text alongside embeddings (embeddings are lossy)  
✅ Consistent tokenization for indexing and querying  
✅ Proper chunking with token limits (300-512 tokens)  
✅ Content-aware caching with hashing  
✅ Hierarchical retrieval for complex documents  
❌ Don't pass embeddings directly to LLMs  

## 📊 Monitoring

Prometheus metrics available at `/metrics`:
- `rag_search_requests_total`
- `rag_search_duration_seconds`
- `rag_embeddings_generated_total`
- `rag_cache_hits_total`
- `rag_cache_misses_total`
- `rag_documents_indexed_total`

## 🌐 Production Deployment

```yaml
# Kubernetes example
apiVersion: apps/v1
kind: Deployment
metadata:
  name: embedding-service
spec:
  replicas: 3
  template:
    spec:
      containers:
      - name: embedding-service
        image: embedding-service:latest
        ports:
        - containerPort: 8000
        env:
        - name: VECTOR_DB_URI
          value: mongodb://mongo-service:27017
        - name: REDIS_HOST
          value: redis-service
```

## 📝 Notes

- Embedding model: all-MiniLM-L6-v2 (384 dimensions)
- Default chunk size: 300 tokens
- Default overlap: 50 tokens
- Cache TTL: 24 hours
- Supported databases: MongoDB (default), In-Memory, others extensible

## 🔗 References

- [Medium Article](https://medium.com/@sharanharsoor/the-complete-guide-to-embeddings-and-rag-from-theory-to-production-758a16d747ac)
- [Sentence Transformers](https://www.sbert.net/)
- [MongoDB](https://www.mongodb.com/)
- [FastAPI](https://fastapi.tiangolo.com/)

## ✨ Next Steps

1. Customize configuration in `config/.env`
2. Start with Docker: `docker-compose up -d`
3. Test endpoints in Swagger: http://localhost:8000/docs
4. Run examples: `python example.py`
5. Deploy to production with monitoring

---

**Built from:** The Complete Guide to Embeddings and RAG: From Theory to Production by Sharan Harsoor
