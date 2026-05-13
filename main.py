"""Entry point for embedding service."""

import uvicorn
from embedding_service.main import app
from embedding_service.config import settings
from embedding_service.utils import get_logger

logger = get_logger(__name__)


if __name__ == "__main__":
    logger.info(
        f"Starting {settings.service_name} on "
        f"{settings.service_host}:{settings.service_port}"
    )
    uvicorn.run(
        app,
        host=settings.service_host,
        port=settings.service_port,
        log_config=None,
    )
