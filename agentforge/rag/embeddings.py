"""Embedding providers for RAG system."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    """Abstract base for embedding models."""

    dimension: int = 0

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        ...

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(t) for t in texts]


class OpenAIEmbedding(EmbeddingProvider):
    """OpenAI embedding API provider."""

    dimension = 1536

    def __init__(self, api_key: str | None = None, model: str = "text-embedding-3-small") -> None:
        self.api_key = api_key
        self.model = model
        self._client: Any = None

    def _ensure(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError("openai package required: pip install openai")
        self._client = AsyncOpenAI(api_key=self.api_key)
        return self._client

    async def embed(self, text: str) -> list[float]:
        client = self._ensure()
        text = text.replace("\n", " ")[:8000]
        resp = await client.embeddings.create(input=[text], model=self.model)
        return resp.data[0].embedding

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        client = self._ensure()
        cleaned = [t.replace("\n", " ")[:8000] for t in texts]
        resp = await client.embeddings.create(input=cleaned, model=self.model)
        sorted_data = sorted(resp.data, key=lambda x: x.index)
        return [d.embedding for d in sorted_data]


class LocalEmbedding(EmbeddingProvider):
    """Local sentence-transformers embedding provider."""

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2") -> None:
        self.model_name = model_name
        self._model: Any = None
        self._dimension: int = 0

    @property
    def dimension(self) -> int:
        return self._dimension

    def _ensure(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("sentence-transformers required: pip install sentence-transformers")
        logger.info("Loading embedding model: %s", self.model_name)
        self._model = SentenceTransformer(self.model_name)
        self._dimension = self._model.get_sentence_embedding_dimension()
        return self._model

    async def embed(self, text: str) -> list[float]:
        model = self._ensure()
        emb = model.encode(text, normalize_embeddings=True)
        return emb.tolist()

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure()
        embs = model.encode(texts, normalize_embeddings=True)
        return [e.tolist() for e in embs]
