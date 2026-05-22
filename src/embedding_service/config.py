"""Configuration management for embedding service."""

from pydantic import Field
from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Service
    service_name: str = Field(default="embedding-service", validation_alias="SERVICE_NAME")
    service_port: int = Field(default=8000, validation_alias="SERVICE_PORT")
    service_host: str = Field(default="0.0.0.0", validation_alias="SERVICE_HOST")
    debug: bool = Field(default=False, validation_alias="DEBUG")

    # Embedding Model
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        validation_alias="EMBEDDING_MODEL",
    )
    embedding_batch_size: int = Field(default=32, validation_alias="EMBEDDING_BATCH_SIZE")
    embedding_cache_ttl: int = Field(default=86400, validation_alias="EMBEDDING_CACHE_TTL")  # 24 hours

    # Vector Database
    vector_db_type: str = Field(default="mongo", validation_alias="VECTOR_DB_TYPE")
    vector_db_uri: str = Field(default="mongodb://localhost:27017", validation_alias="VECTOR_DB_URI")
    vector_db_name: str = Field(default="embedding_service", validation_alias="VECTOR_DB_NAME")
    vector_db_collection: str = Field(default="document_chunks", validation_alias="VECTOR_DB_COLLECTION")

    # Redis Caching
    redis_host: str = Field(default="localhost", validation_alias="REDIS_HOST")
    redis_port: int = Field(default=6379, validation_alias="REDIS_PORT")
    redis_db: int = Field(default=0, validation_alias="REDIS_DB")
    redis_password: Optional[str] = Field(default=None, validation_alias="REDIS_PASSWORD")
    redis_ttl: int = Field(default=86400, validation_alias="REDIS_TTL")

    # Chunking
    max_chunk_tokens: int = Field(default=300, validation_alias="MAX_CHUNK_TOKENS")
    chunk_overlap_tokens: int = Field(default=50, validation_alias="CHUNK_OVERLAP_TOKENS")
    chunking_strategy: str = Field(default="semantic", validation_alias="CHUNKING_STRATEGY")  # semantic, token_based, hybrid

    # Logging
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    log_format: str = Field(default="json", validation_alias="LOG_FORMAT")

    # Metrics
    enable_metrics: bool = Field(default=True, validation_alias="ENABLE_METRICS")
    metrics_port: int = Field(default=9090, validation_alias="METRICS_PORT")

    model_config = SettingsConfigDict(
        env_file="config/.env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
