"""Vector database abstraction layer."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import time
import numpy as np
from ..models import DocumentChunk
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


class MongoVectorStore(VectorStore):
    """MongoDB vector database implementation.

    This implementation stores embeddings in MongoDB and computes cosine
    similarity in application code during search.
    """

    def __init__(
        self,
        uri: str,
        db_name: str = "embedding_service",
        collection_name: str = "document_chunks",
    ):
        """Initialize MongoDB client."""
        try:
            from pymongo import MongoClient

            self.client = MongoClient(uri)
            self.db = self.client[db_name]
            self.collection = self.db[collection_name]
            self.collection_name = collection_name
            self._ensure_collection()
            logger.info("MongoDB client initialized")
        except Exception as e:
            logger.error(f"Failed to initialize MongoDB: {e}")
            raise

    def _ensure_collection(self):
        """Ensure indexes exist."""
        try:
            # Unique chunk identifier allows idempotent upserts.
            self.collection.create_index("id", unique=True)
            self.collection.create_index("metadata.document_id")
        except Exception as e:
            logger.error(f"Failed to ensure MongoDB collection indexes: {e}")
            raise

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        vec_a = np.array(a, dtype=np.float32)
        vec_b = np.array(b, dtype=np.float32)

        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

    def add_chunks(self, chunks: List[DocumentChunk]) -> bool:
        """Add chunks to MongoDB."""
        try:
            from pymongo import UpdateOne

            operations = []
            for chunk in chunks:
                if chunk.embedding is None:
                    logger.warning(f"Chunk {chunk.id} has no embedding, skipping")
                    continue

                doc = {
                    "id": chunk.id,
                    "text": chunk.text,
                    "embedding": chunk.embedding,
                    "token_count": chunk.token_count,
                    "metadata": {
                        "document_id": chunk.metadata.document_id,
                        "chunk_index": chunk.metadata.chunk_index,
                        "source": chunk.metadata.source,
                        "page_number": chunk.metadata.page_number,
                        "offset_start": chunk.metadata.offset_start,
                        "offset_end": chunk.metadata.offset_end,
                        "custom_metadata": chunk.metadata.custom_metadata,
                    },
                }
                operations.append(
                    UpdateOne({"id": chunk.id}, {"$set": doc}, upsert=True)
                )

            if operations:
                self.collection.bulk_write(operations, ordered=False)
                logger.info(f"Added {len(operations)} chunks to MongoDB")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to add chunks to MongoDB: {e}")
            return False

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search in MongoDB by cosine similarity."""
        try:
            start_time = time.time()

            mongo_query = {}
            if filters:
                for key, value in filters.items():
                    if "." in key:
                        mongo_query[key] = value
                    else:
                        mongo_query[f"metadata.{key}"] = value

            projection = {
                "_id": 0,
                "id": 1,
                "text": 1,
                "embedding": 1,
                "metadata": 1,
            }
            documents = list(self.collection.find(mongo_query, projection))

            scored_results = []
            for doc in documents:
                embedding = doc.get("embedding")
                if not embedding:
                    continue

                score = self._cosine_similarity(query_embedding, embedding)
                scored_results.append(
                    {
                        "id": doc.get("id"),
                        "score": score,
                        "text": doc.get("text", ""),
                        "metadata": doc.get("metadata", {}),
                    }
                )

            scored_results.sort(key=lambda x: x["score"], reverse=True)
            results = scored_results[:top_k]

            latency_ms = (time.time() - start_time) * 1000
            MetricsRecorder.record_vector_db_query(latency_ms)
            return results
        except Exception as e:
            logger.error(f"Search failed: {e}")
            MetricsRecorder.record_vector_db_query(0, status="error")
            return []

    def delete_document(self, document_id: str) -> bool:
        """Delete document from MongoDB."""
        try:
            result = self.collection.delete_many({"metadata.document_id": document_id})
            logger.info(
                f"Deleted {result.deleted_count} chunks for document {document_id}"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to delete document: {e}")
            return False

    def health_check(self) -> bool:
        """Check MongoDB health."""
        try:
            self.client.admin.command("ping")
            return True
        except Exception as e:
            logger.error(f"MongoDB health check failed: {e}")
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
