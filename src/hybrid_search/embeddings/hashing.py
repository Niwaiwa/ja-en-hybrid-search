from __future__ import annotations

import hashlib
import math

from hybrid_search.tokens import tokens


class HashingEmbedder:
    """Deterministic hashing embedder for tests and the offline sample path.

    This is not a semantic model. It exists so indexing and evaluation run
    without downloading weights. Scores from this embedder are pipeline smoke
    numbers, not retrieval quality.
    """

    provider = "hashing"

    def __init__(self, name: str, dimension: int, seed: int = 2026) -> None:
        if dimension < 2:
            raise ValueError("hashing dimension must be >= 2")
        self.name = name
        self.dimension = dimension
        self.seed = seed
        self.model_id = f"hashing:{seed}:{dimension}"
        self.prompt_style = "none"

    def embed_documents(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
        return [self._embed(self._document_text(title, text)) for title, text in pairs]

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return [self._embed(query) for query in queries]

    @staticmethod
    def _document_text(title: str, text: str) -> str:
        title = title.strip()
        text = text.strip()
        if title and text:
            return f"{title}\n{text}"
        return title or text or " "

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for tok in tokens(text):
            digest = hashlib.blake2b(f"{self.seed}:{tok}".encode(), digest_size=8).digest()
            hashed = int.from_bytes(digest, "little")
            index = hashed % self.dimension
            sign = 1.0 if (hashed >> 8) & 1 else -1.0
            vec[index] += sign
        norm = math.sqrt(sum(value * value for value in vec)) or 1.0
        return [value / norm for value in vec]
