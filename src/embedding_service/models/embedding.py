"""Embedding model management and generation."""

import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union
from ..config import settings
from ..utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingModel:
    """Manages embedding model loading and inference."""

    def __init__(self, model_name: str = None):
        """Initialize embedding model."""
        self.model_name = model_name or settings.embedding_model
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        self._load_model()

    def _load_model(self):
        """Load the embedding model."""
        try:
            logger.info(f"Loading model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name, device=self.device, cache_folder=settings.model_cache_dir)
            logger.info(f"Model loaded successfully. Dimensions: {self.get_embedding_dimension()}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def get_embedding_dimension(self) -> int:
        """Get embedding dimension."""
        if self.model:
            return self.model.get_sentence_embedding_dimension()
        return 0

    def embed_texts(
        self,
        texts: List[str],
        normalize: bool = True,
        batch_size: int = None,
    ) -> np.ndarray:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed
            normalize: Whether to normalize embeddings
            batch_size: Batch size for processing

        Returns:
            Array of embeddings
        """
        if not texts:
            logger.warning("Empty text list provided")
            return np.array([])

        batch_size = batch_size or settings.embedding_batch_size

        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
            )
            logger.debug(f"Generated {len(embeddings)} embeddings")
            return embeddings
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise

    def embed_text(self, text: str, normalize: bool = True) -> np.ndarray:
        """Generate embedding for a single text."""
        embeddings = self.embed_texts([text], normalize=normalize)
        return embeddings[0] if len(embeddings) > 0 else np.array([])

    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings."""
        if len(embedding1) == 0 or len(embedding2) == 0:
            return 0.0

        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(
            [embedding1], [embedding2]
        )[0][0]

    def find_similar(
        self,
        query_embedding: np.ndarray,
        candidates: List[np.ndarray],
        top_k: int = 5,
    ) -> List[tuple]:
        """Find top-k most similar embeddings."""
        if not candidates:
            return []

        from sklearn.metrics.pairwise import cosine_similarity

        similarities = cosine_similarity([query_embedding], candidates)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            (idx, similarities[idx])
            for idx in top_indices
        ]
