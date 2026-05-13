"""Content deduplication utilities."""

import hashlib
from typing import List, Set


class ContentDeduplicator:
    """Handles content deduplication for efficient embedding generation."""

    @staticmethod
    def get_content_hash(content: str) -> str:
        """Generate SHA256 hash of content."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def deduplicate_chunks(chunks: List[str]) -> tuple:
        """
        Remove duplicate chunks from a list.

        Returns:
            Tuple of (unique_chunks, duplicate_count, hash_map)
        """
        seen_hashes: Set[str] = set()
        unique_chunks = []
        hash_map = {}

        for chunk in chunks:
            chunk_hash = ContentDeduplicator.get_content_hash(chunk)
            if chunk_hash not in seen_hashes:
                seen_hashes.add(chunk_hash)
                unique_chunks.append(chunk)
                hash_map[chunk_hash] = chunk
            else:
                # Track duplicates
                if "duplicates" not in hash_map:
                    hash_map["duplicates"] = 0
                hash_map["duplicates"] += 1

        duplicate_count = len(chunks) - len(unique_chunks)
        return unique_chunks, duplicate_count, hash_map

    @staticmethod
    def calculate_dedup_ratio(
        original_count: int, deduplicated_count: int
    ) -> float:
        """Calculate deduplication ratio as percentage."""
        if original_count == 0:
            return 0.0
        return ((original_count - deduplicated_count) / original_count) * 100
