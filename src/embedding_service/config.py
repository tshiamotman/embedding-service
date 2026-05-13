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

    # Vector Database
    vector_db_type: str = "qdrant"
    vector_db_host: str = "localhost"
    vector_db_port: int = 6333
    vector_db_api_key: Optional[str] = None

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

    class Config:
        env_file = "config/.env"
        env_file_encoding = "utf-8"


settings = Settings()
