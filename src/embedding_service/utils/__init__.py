"""Utility modules for embedding service."""

from .logger import get_logger
from .metrics import MetricsRecorder
from .deduplication import ContentDeduplicator

__all__ = [
    "get_logger",
    "MetricsRecorder",
    "ContentDeduplicator",
]
