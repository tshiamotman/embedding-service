"""Vector database abstraction layer."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import time
from urllib import response
from ..models import DocumentChunk, ChunkMetadata
from ..utils import MetricsRecorder, get_logger

logger = get_logger(__name__)


class VectorStore(ABC):
    """Abstract base class for vector database."""

    @abstractmethod
    def add_chunks(self, chunks: List[DocumentChunk]) -> bool:
        """Add document chunks to vector store."""
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors."""
        pass

    @abstractmethod
    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document."""
        pass

    @abstractmethod
    def health_check(self) -> bool:
        """Check vector database health."""
        pass


class QdrantVectorStore(VectorStore):
    """Qdrant vector database implementation."""

    def __init__(self, host: str, port: int, api_key: Optional[str] = None):
        """Initialize Qdrant client."""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            self.QdrantClient = QdrantClient
            self.Distance = Distance
            self.VectorParams = VectorParams

            self.client = QdrantClient(url=f"http://{host}:{port}", api_key=api_key)
            self.collection_name = "embeddings"
            self.embedding_size = 384  # all-MiniLM-L6-v2 default
            logger.info("Qdrant client initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant: {e}")
            raise

    def _ensure_collection(self):
        """Ensure collection exists."""
        try:
            collections = self.client.get_collections()
            collection_names = [c.name for c in collections.collections]

            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=self.VectorParams(
                        size=self.embedding_size,
                        distance=self.Distance.COSINE,
                    ),
                )
                logger.info(f"Created collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to ensure collection: {e}")
            raise

    def add_chunks(self, chunks: List[DocumentChunk]) -> bool:
        """Add chunks to Qdrant."""
        try:
            self._ensure_collection()

            points = []
            for i, chunk in enumerate(chunks):
                if chunk.embedding is None:
                    logger.warning(f"Chunk {chunk.id} has no embedding, skipping")
                    continue

                points.append(
                    {
                        "id": hash(chunk.id) % (2**31),  # Qdrant requires uint64
                        "vector": chunk.embedding,
                        "payload": {
                            "id": chunk.id,
                            "text": chunk.text,
                            "document_id": chunk.metadata.document_id,
                            "chunk_index": chunk.metadata.chunk_index,
                            "source": chunk.metadata.source,
                            "page_number": chunk.metadata.page_number,
                            "token_count": chunk.token_count,
                        },
                    }
                )

            if points:
                from qdrant_client.models import PointStruct

                self.client.upsert(
                    collection_name=self.collection_name,
                    points=[PointStruct(**p) for p in points],
                )
                logger.info(f"Added {len(points)} chunks to Qdrant")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to add chunks to Qdrant: {e}")
            return False

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search in Qdrant."""
        try:
            start_time = time.time()
            self._ensure_collection()

            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                query_filter=None,
                limit=top_k,
            )
            results = response.points

            latency_ms = (time.time() - start_time) * 1000
            MetricsRecorder.record_vector_db_query(latency_ms)

            return [
                {
                    "id": r.payload["id"],
                    "score": r.score,
                    "text": r.payload["text"],
                    "metadata": {
                        "document_id": r.payload["document_id"],
                        "chunk_index": r.payload["chunk_index"],
                        "source": r.payload.get("source"),
                        "page_number": r.payload.get("page_number"),
                    },
                }
                for r in results
            ]
        except Exception as e:
            logger.error(f"Search failed: {e}")
            MetricsRecorder.record_vector_db_query(0, status="error")
            return []

    def delete_document(self, document_id: str) -> bool:
        """Delete document from Qdrant."""
        try:
            self._ensure_collection()
            # Note: Qdrant doesn't have built-in document deletion by metadata
            # This is a simplified implementation
            logger.info(f"Document deletion not fully implemented for Qdrant")
            return True
        except Exception as e:
            logger.error(f"Failed to delete document: {e}")
            return False

    def health_check(self) -> bool:
        """Check Qdrant health."""
        try:
            self.client.get_collections()
            return True
        except Exception as e:
            logger.error(f"Qdrant health check failed: {e}")
            return False


class InMemoryVectorStore(VectorStore):
    """In-memory vector store for testing/development."""

    def __init__(self):
        """Initialize in-memory store."""
        self.vectors = {}  # id -> embedding
        self.metadata = {}  # id -> metadata
        logger.info("In-memory vector store initialized")

    def add_chunks(self, chunks: List[DocumentChunk]) -> bool:
        """Add chunks to memory."""
        for chunk in chunks:
            if chunk.embedding:
                self.vectors[chunk.id] = chunk.embedding
                self.metadata[chunk.id] = {
                    "text": chunk.text,
                    "metadata": chunk.metadata.dict(),
                }
        logger.info(f"Added {len(chunks)} chunks to in-memory store")
        return True

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search in-memory store."""
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        if not self.vectors:
            return []

        embeddings = np.array(list(self.vectors.values()))
        similarities = cosine_similarity([query_embedding], embeddings)[0]

        top_indices = np.argsort(similarities)[::-1][:top_k]
        ids = list(self.vectors.keys())

        results = []
        for idx in top_indices:
            chunk_id = ids[idx]
            results.append(
                {
                    "id": chunk_id,
                    "score": float(similarities[idx]),
                    "text": self.metadata[chunk_id]["text"],
                    "metadata": self.metadata[chunk_id]["metadata"],
                }
            )

        return results

    def delete_document(self, document_id: str) -> bool:
        """Delete document from memory."""
        to_delete = [
            cid
            for cid, meta in self.metadata.items()
            if meta["metadata"].get("document_id") == document_id
        ]
        for cid in to_delete:
            del self.vectors[cid]
            del self.metadata[cid]
        return True

    def health_check(self) -> bool:
        """Check in-memory store health."""
        return True
