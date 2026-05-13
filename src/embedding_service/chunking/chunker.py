"""Document chunking strategies."""

from typing import List, Tuple
from transformers import AutoTokenizer
from nltk.tokenize import sent_tokenize
import nltk
from ..config import settings
from ..utils.logger import get_logger

logger = get_logger(__name__)

# Download required NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")


class TokenCounter:
    """Counts tokens in text using HuggingFace tokenizer."""

    def __init__(self, model_name: str = None):
        """Initialize token counter."""
        self.model_name = model_name or settings.embedding_model
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            logger.info(f"Tokenizer loaded for model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")
            raise

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text))

    def get_token_ids(self, text: str) -> List[int]:
        """Get token IDs for text."""
        return self.tokenizer.encode(text)

    def decode_token_ids(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text."""
        return self.tokenizer.decode(token_ids)


class FixedSizeChunker:
    """Chunks documents by fixed token size with overlap."""

    def __init__(
        self,
        chunk_size: int = None,
        overlap: int = None,
        model_name: str = None,
    ):
        """Initialize chunker."""
        self.chunk_size = chunk_size or settings.max_chunk_tokens
        self.overlap = overlap or settings.chunk_overlap_tokens
        self.token_counter = TokenCounter(model_name)
        logger.info(
            f"FixedSizeChunker: chunk_size={self.chunk_size}, overlap={self.overlap}"
        )

    def chunk(self, text: str) -> List[str]:
        """Chunk text by fixed token size."""
        tokens = self.token_counter.get_token_ids(text)
        chunks = []

        for i in range(0, len(tokens), self.chunk_size - self.overlap):
            chunk_tokens = tokens[i : i + self.chunk_size]
            chunk_text = self.token_counter.decode_token_ids(chunk_tokens)
            chunks.append(chunk_text)

        logger.debug(f"Created {len(chunks)} chunks from {len(tokens)} tokens")
        return chunks


class SemanticChunker:
    """Chunks documents by semantic boundaries (sentences)."""

    def __init__(
        self,
        max_tokens: int = None,
        model_name: str = None,
    ):
        """Initialize semantic chunker."""
        self.max_tokens = max_tokens or settings.max_chunk_tokens
        self.token_counter = TokenCounter(model_name)
        logger.info(f"SemanticChunker: max_tokens={self.max_tokens}")

    def chunk(self, text: str) -> List[str]:
        """Chunk text by semantic boundaries."""
        sentences = sent_tokenize(text)
        chunks = []
        current_chunk = ""
        current_tokens = 0

        for sentence in sentences:
            sentence_tokens = self.token_counter.count_tokens(sentence)

            if current_tokens + sentence_tokens <= self.max_tokens:
                current_chunk += sentence + " "
                current_tokens += sentence_tokens
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
                current_tokens = sentence_tokens

        if current_chunk:
            chunks.append(current_chunk.strip())

        logger.debug(f"Created {len(chunks)} semantic chunks")
        return chunks


class HybridChunker:
    """Combines semantic and token-based chunking."""

    def __init__(
        self,
        max_tokens: int = None,
        overlap: int = None,
        model_name: str = None,
    ):
        """Initialize hybrid chunker."""
        self.semantic_chunker = SemanticChunker(max_tokens, model_name)
        self.token_chunker = FixedSizeChunker(max_tokens, overlap, model_name)
        self.max_tokens = max_tokens or settings.max_chunk_tokens
        logger.info(f"HybridChunker: max_tokens={self.max_tokens}")

    def chunk(self, text: str) -> List[str]:
        """Chunk text using hybrid approach."""
        semantic_chunks = self.semantic_chunker.chunk(text)
        final_chunks = []

        for chunk in semantic_chunks:
            chunk_tokens = self.semantic_chunker.token_counter.count_tokens(chunk)

            if chunk_tokens > self.max_tokens:
                logger.debug(
                    f"Semantic chunk too large ({chunk_tokens} tokens), "
                    f"falling back to token chunking"
                )
                token_chunks = self.token_chunker.chunk(chunk)
                final_chunks.extend(token_chunks)
            else:
                final_chunks.append(chunk)

        logger.debug(f"Created {len(final_chunks)} hybrid chunks")
        return final_chunks


class DocumentChunker:
    """Factory for creating appropriate chunker."""

    @staticmethod
    def create(
        strategy: str = None,
        chunk_size: int = None,
        overlap: int = None,
        model_name: str = None,
    ):
        """Create chunker based on strategy."""
        strategy = strategy or settings.chunking_strategy
        chunk_size = chunk_size or settings.max_chunk_tokens
        overlap = overlap or settings.chunk_overlap_tokens

        if strategy == "token_based":
            return FixedSizeChunker(chunk_size, overlap, model_name)
        elif strategy == "semantic":
            return SemanticChunker(chunk_size, model_name)
        elif strategy == "hybrid":
            return HybridChunker(chunk_size, overlap, model_name)
        else:
            logger.warning(f"Unknown strategy '{strategy}', using semantic")
            return SemanticChunker(chunk_size, model_name)
