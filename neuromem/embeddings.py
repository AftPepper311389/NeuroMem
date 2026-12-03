"""Optional embedding adapters. No model is downloaded unless configured."""
from __future__ import annotations
from typing import Protocol
import math


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> list[float]:
        """Return a dense vector representation of text."""


class SentenceTransformerProvider:
    """Optional local embedding adapter; install the embeddings extra to use it."""
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Install with: pip install 'neuromem[embeddings]'") from exc
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> list[float]:
        vector = self.model.encode(text, normalize_embeddings=True)
        return [float(value) for value in vector]


def cosine_similarity(left: list[float] | None, right: list[float] | None) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    a_norm = math.sqrt(sum(a * a for a in left))
    b_norm = math.sqrt(sum(b * b for b in right))
    if not a_norm or not b_norm:
        return 0.0
    return max(0.0, min(1.0, dot / (a_norm * b_norm)))
