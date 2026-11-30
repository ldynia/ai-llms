import json
import urllib.request
from typing import Callable
from dataclasses import dataclass


@dataclass
class Response:
    """Structured response from LLM calls."""
    content: str = ""
    reasoning: str | None = None
    tool_call: dict | None = None
    metadata: dict | None = None


@dataclass
class Step:
    """A single step in an agent's trajectory."""
    thought: str = ""
    action: dict | None = None
    observation: str | None = None
    answer: str | None = None
    metadata: dict | None = None


class EmbeddingModel:
    """Generate embeddings."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434/v1"):
        """Initialize the embedding model with the given model."""
        self.model = model
        self.base_url = base_url

    def embed(self, text: str) -> list[float]:
        """Convert text into a numerical vector."""
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"model": self.model, "input": text}).encode(),
            headers={"Content-Type": "application/json"},
        )

        with urllib.request.urlopen(request) as resp:
            response = json.loads(resp.read())

        return response["data"][0]["embedding"]


@dataclass
class Benchmark:
    name: str
    examples: list[dict]
    scorer: Callable
