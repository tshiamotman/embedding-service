"""Client library for embedding service API."""

import requests
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class SearchResult:
    """Search result from API."""
    id: str
    text: Optional[str]
    score: float
    document_id: str


class EmbeddingServiceClient:
    """Client for embedding service API."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        """Initialize client."""
        self.base_url = base_url
        self.api_url = f"{base_url}/api/v1"

    def search(
        self,
        query: str,
        top_k: int = 5,
        include_text: bool = True,
    ) -> List[SearchResult]:
        """Search for similar documents."""
        response = requests.post(
            f"{self.api_url}/search",
            json={
                "query": query,
                "top_k": top_k,
                "include_text": include_text,
                "include_score": True,
            },
        )
        response.raise_for_status()
        data = response.json()

        results = []
        for result in data["results"]:
            results.append(
                SearchResult(
                    id=result["id"],
                    text=result["text"],
                    score=result["score"],
                    document_id=result["metadata"]["document_id"],
                )
            )
        return results

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts."""
        response = requests.post(
            f"{self.api_url}/embeddings",
            json={"texts": texts, "normalize": True},
        )
        response.raise_for_status()
        return response.json()["embeddings"]

    def index_document(
        self,
        document_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Index a document."""
        response = requests.post(
            f"{self.api_url}/index",
            json={
                "document_id": document_id,
                "content": content,
                "metadata": metadata or {},
            },
        )
        response.raise_for_status()
        return response.json()

    def delete_document(self, document_id: str) -> bool:
        """Delete a document."""
        response = requests.delete(
            f"{self.api_url}/documents/{document_id}"
        )
        return response.status_code == 200

    def health(self) -> Dict[str, Any]:
        """Check service health."""
        response = requests.get(f"{self.api_url}/health")
        response.raise_for_status()
        return response.json()

    def metrics(self) -> str:
        """Get Prometheus metrics."""
        response = requests.get(f"{self.base_url}/metrics")
        response.raise_for_status()
        return response.text


# Example usage
if __name__ == "__main__":
    client = EmbeddingServiceClient()

    # Check health
    print("Health:", client.health())

    # Index documents
    client.index_document(
        document_id="doc1",
        content="The dog is running in the park",
    )

    # Search
    results = client.search("What is the dog doing?", top_k=3)
    for result in results:
        print(f"- {result.text} (score: {result.score:.3f})")

    # Generate embeddings
    embeddings = client.embed(["Hello world", "How are you"])
    print(f"Generated {len(embeddings)} embeddings")
