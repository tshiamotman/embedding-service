"""Configuration management for embedding service."""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Service
    service_name: str = "embedding-service"
    service_port: int = 8000
    service_host: str = "0.0.0.0"
    debug: bool = False

    # Embedding Model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 32
    embedding_cache_ttl: int = 86400  # 24 hours

    # MongoDB Configuration
    mongo_host: str = "localhost"
    mongo_port: int = 27017
    mongo_db: str = "embedding_service"
    mongo_collection: str = "chunks"
    mongo_username: Optional[str] = None
    mongo_password: Optional[str] = None

    # Redis Caching
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None
    redis_ttl: int = 86400

    # Chunking
    max_chunk_tokens: int = 300
    chunk_overlap_tokens: int = 50
    chunking_strategy: str = "semantic"  # semantic, token_based, hybrid

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"

    # Metrics
    enable_metrics: bool = True
    metrics_port: int = 9090

    # Model Cache
    model_cache_dir: str = "./model_cache"

    class Config:
        env_file = "config/.env"
        env_file_encoding = "utf-8"


settings = Settings()
