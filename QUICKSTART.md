"""Project setup and development guide.

QUICK START
===========

### Option 1: Docker (Recommended)
docker-compose up -d
# Qdrant: http://localhost:6333
# Redis: http://localhost:6379
# Service: http://localhost:8000
# Metrics: http://localhost:9090

### Option 2: Local Setup
python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
python -m nltk.downloader punkt
cp config/.env.example config/.env

# Start dependencies (Redis, Qdrant) separately
redis-server
# Then in another terminal:
python main.py


API ENDPOINTS
=============

POST /api/v1/search
  Search for similar documents
  {
    "query": "What is photosynthesis?",
    "top_k": 5,
    "include_text": true
  }

POST /api/v1/embeddings
  Generate embeddings
  {
    "texts": ["text1", "text2"],
    "normalize": true
  }

POST /api/v1/index
  Index a document
  {
    "document_id": "doc_1",
    "content": "Document content...",
    "metadata": {"source": "article"}
  }

DELETE /api/v1/documents/{document_id}
  Delete a document

GET /api/v1/health
  Health check

GET /metrics
  Prometheus metrics


EXAMPLES
========

# Python client
from client import EmbeddingServiceClient
client = EmbeddingServiceClient()
results = client.search("query")

# Run demo
python example.py

# Run benchmarks
python benchmark.py

# Quick demo
python dev_utils.py

# Run tests
pytest tests/ -v


CONFIGURATION
=============

Edit config/.env:
- SERVICE_PORT: Service port (default: 8000)
- EMBEDDING_MODEL: Model name (default: all-MiniLM-L6-v2)
- VECTOR_DB_TYPE: qdrant, milvus, elasticsearch (default: qdrant)
- VECTOR_DB_HOST: Database host (default: localhost)
- REDIS_HOST: Redis host (default: localhost)
- CHUNKING_STRATEGY: semantic, token_based, hybrid
- MAX_CHUNK_TOKENS: Chunk size in tokens (default: 300)


PROJECT STRUCTURE
=================

src/embedding_service/
├── models/              # Data models and embedding model
├── chunking/            # Document chunking strategies
├── storage/             # Vector database abstraction
├── api/                 # FastAPI endpoints
├── utils/               # Utilities: logging, caching, metrics
├── config.py            # Configuration
├── rag_service.py       # Core RAG service
└── main.py              # FastAPI app

tests/
├── test_integration.py  # Integration tests

config/
├── .env.example         # Config template

Docker:
├── Dockerfile           # Production image
├── docker-compose.yml   # Local development
"""

print(__doc__)
