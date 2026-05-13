"""Caching utilities for embedding service."""

import hashlib
import json
import redis
from typing import Any, Optional
from .logger import get_logger

logger = get_logger(__name__)


class ContentHashCache:
    """Redis-based cache with content hashing for deduplication."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: Optional[str] = None,
        ttl: int = 86400,
    ):
        """Initialize cache with Redis connection."""
        self.redis_client = redis.Redis(
            host=host, port=port, db=db, password=password, decode_responses=True
        )
        self.ttl = ttl
        self.prefix = "embed:"

    @staticmethod
    def get_content_hash(content: str) -> str:
        """Generate SHA256 hash of content for deduplication."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def get_embedding(self, text: str) -> Optional[list]:
        """Retrieve cached embedding if exists."""
        cache_key = f"{self.prefix}{self.get_content_hash(text)}"
        try:
            cached = self.redis_client.get(cache_key)
            if cached:
                logger.debug(f"Cache hit for key: {cache_key}")
                return json.loads(cached)
        except redis.RedisError as e:
            logger.warning(f"Cache retrieval failed: {e}")
        return None

    def set_embedding(self, text: str, embedding: list) -> bool:
        """Cache embedding with TTL."""
        cache_key = f"{self.prefix}{self.get_content_hash(text)}"
        try:
            self.redis_client.setex(
                cache_key, self.ttl, json.dumps(embedding)
            )
            logger.debug(f"Cached embedding for key: {cache_key}")
            return True
        except redis.RedisError as e:
            logger.warning(f"Cache write failed: {e}")
            return False

    def clear_cache(self) -> bool:
        """Clear all embedding cache entries."""
        try:
            pattern = f"{self.prefix}*"
            keys = self.redis_client.keys(pattern)
            if keys:
                self.redis_client.delete(*keys)
                logger.info(f"Cleared {len(keys)} cache entries")
            return True
        except redis.RedisError as e:
            logger.warning(f"Cache clear failed: {e}")
            return False

    def get_cache_stats(self) -> dict:
        """Get cache statistics."""
        try:
            info = self.redis_client.info()
            keys = self.redis_client.keys(f"{self.prefix}*")
            return {
                "total_keys": len(keys),
                "memory_usage": info.get("used_memory_human", "N/A"),
                "connected": True,
            }
        except redis.RedisError:
            return {"connected": False}
