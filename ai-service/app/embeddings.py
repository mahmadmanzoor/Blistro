"""Embedding providers.

- local: a sentence-transformers model on this machine (default BAAI/bge-base-en-v1.5,
  768 dims). Anthropic has no embeddings API, so embeddings stay local: no key, no
  per-token cost, and document text never leaves the server for embedding.
- fake: a deterministic hash embedding for tests (no model download, stable vectors,
  shared words score higher).

bge models expect an instruction prefix on search queries (not on passages), so
queries go through `embed_query`."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Protocol

from app.config import get_settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    dims: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedder:
    def __init__(self, model: str, dims: int, batch_size: int = 32):
        self.model_name = model
        self.dims = dims
        self.batch_size = batch_size
        self._model = None
        self._lock = asyncio.Lock()
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model.lower() else ""

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
            got = self._model.get_sentence_embedding_dimension()
            if got != self.dims:
                raise RuntimeError(
                    f"{self.model_name} makes {got}-dim vectors but EMBEDDING_DIMS={self.dims}"
                )
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self._load().encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        return vecs.tolist()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        clean = [t.replace("\n", " ").strip() or " " for t in texts]
        # CPU-bound; one encode at a time, off the event loop.
        async with self._lock:
            return await asyncio.to_thread(self._encode, clean)

    async def embed_query(self, text: str) -> list[float]:
        [vec] = await self.embed([self.query_prefix + text])
        return vec


_TOKEN = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Bag-of-words hashed into a fixed vector, L2-normalised."""

    def __init__(self, dims: int):
        self.dims = dims

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        for tok in _TOKEN.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
            vec[h % self.dims] += 1.0 if (h >> 63) == 0 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._one(text)


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        s = get_settings()
        if s.embeddings_provider == "fake":
            _embedder = FakeEmbedder(s.embedding_dims)
        else:
            _embedder = LocalEmbedder(s.embedding_model, s.embedding_dims)
    return _embedder


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
