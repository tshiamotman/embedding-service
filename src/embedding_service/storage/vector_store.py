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


class MongoDBVectorStore(VectorStore):
    """MongoDB vector database implementation."""

    def __init__(
        self,
        host: str,
        port: int,
        db_name: str = "embedding_service",
        collection_name: str = "chunks",
        username: Optional[str] = None,
        password: Optional[str] = None,
    ):
        """Initialize MongoDB client."""
        try:
            from pymongo import MongoClient
            from pymongo.errors import ConnectionFailure

            # Build connection string
            if username and password:
                uri = f"mongodb://{username}:{password}@{host}:{port}/{db_name}"
            else:
                uri = f"mongodb://{host}:{port}/{db_name}"

            self.client = MongoClient(uri, serverSelectionTimeoutMS=5000)
            self.db = self.client[db_name]
            self.collection = self.db[collection_name]

            # Verify connection
            self.client.admin.command("ping")
            logger.info("MongoDB client initialized")

            # Create indexes for better query performance
            self._create_indexes()
        except Exception as e:
            logger.error(f"Failed to initialize MongoDB: {e}")
            raise

    def _create_indexes(self):
        """Create necessary indexes for performance."""
        try:
            # Index on document_id for faster document deletion
            self.collection.create_index([("metadata.document_id", 1)])
            # Index on id for unique constraint
            self.collection.create_index([("id", 1)], unique=True)
            logger.info("Indexes created successfully")
        except Exception as e:
            logger.warning(f"Index creation failed (may already exist): {e}")

    def add_chunks(self, chunks: List[DocumentChunk]) -> bool:
        """Add chunks to MongoDB."""
        try:
            documents = []
            for chunk in chunks:
                if chunk.embedding is None:
                    logger.warning(f"Chunk {chunk.id} has no embedding, skipping")
                    continue

                documents.append(
                    {
                        "id": chunk.id,
                        "text": chunk.text,
                        "embedding": chunk.embedding,
                        "metadata": {
                            "document_id": chunk.metadata.document_id,
                            "chunk_index": chunk.metadata.chunk_index,
                            "source": chunk.metadata.source,
                            "page_number": chunk.metadata.page_number,
                        },
                        "token_count": chunk.token_count,
                    }
                )

            if documents:
                # Use replace_one with upsert to avoid duplicate key errors
                for doc in documents:
                    self.collection.replace_one(
                        {"id": doc["id"]}, doc, upsert=True
                    )
                logger.info(f"Added {len(documents)} chunks to MongoDB")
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
        """Search in MongoDB using cosine similarity."""
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np

            start_time = time.time()

            # Fetch all chunks with embeddings
            all_chunks = list(
                self.collection.find(
                    {}, {"id": 1, "text": 1, "embedding": 1, "metadata": 1}
                )
            )

            if not all_chunks:
                return []

            # Calculate similarities
            embeddings = np.array([chunk["embedding"] for chunk in all_chunks])
            similarities = cosine_similarity([query_embedding], embeddings)[0]

            # Get top-k results
            top_indices = np.argsort(similarities)[::-1][:top_k]

            results = []
            for idx in top_indices:
                chunk = all_chunks[idx]
                results.append(
                    {
                        "id": chunk["id"],
                        "score": float(similarities[idx]),
                        "text": chunk["text"],
                        "metadata": {
                            "document_id": chunk["metadata"]["document_id"],
                            "chunk_index": chunk["metadata"]["chunk_index"],
                            "source": chunk["metadata"].get("source"),
                            "page_number": chunk["metadata"].get("page_number"),
                        },
                    }
                )

            latency_ms = (time.time() - start_time) * 1000
            MetricsRecorder.record_vector_db_query(latency_ms)

            return results
        except Exception as e:
            logger.error(f"Search failed: {e}")
            MetricsRecorder.record_vector_db_query(0, status="error")
            return []

    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document."""
        try:
            result = self.collection.delete_many(
                {"metadata.document_id": document_id}
            )
            if result.deleted_count > 0:
                logger.info(
                    f"Deleted {result.deleted_count} chunks for document {document_id}"
                )
                return True
            return False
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
