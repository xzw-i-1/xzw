"""Simple keyword-based fallback embedding — no external dependencies."""

from __future__ import annotations

import math
import re
from collections import Counter


class SimpleKeywordEmbedding:
    """Keyword-based embedding that works without any ML dependencies.
    
    Uses TF-style keyword weighting for semantic matching. Not as accurate as
    real embeddings, but works out of the box for small knowledge bases.
    """

    dimension = 0  # dynamic

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._doc_count = 0

    def _tokenize(self, text: str) -> list[str]:
        text = text.lower()
        tokens = re.findall(r"[\w]+", text)
        stopwords = {
            "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
            "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
            "没有", "看", "好", "自己", "这", "他", "她", "它", "们", "那", "些",
            "什么", "怎么", "为什么", "如何", "哪个", "可以", "因为", "所以",
            "但是", "如果", "虽然", "可能", "这个", "那个", "一个", "我们",
        }
        return [t for t in tokens if t not in stopwords and len(t) > 1]

    def _build_vector(self, tokens: list[str]) -> list[float]:
        counter = Counter(tokens)
        max_count = max(counter.values()) if counter else 1
        vec = []
        for word in sorted(self._vocab.keys()):
            tf = counter.get(word, 0) / max_count
            vec.append(tf)
        return vec

    async def embed(self, text: str) -> list[float]:
        tokens = self._tokenize(text)
        for token in tokens:
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab)
        return self._build_vector(tokens)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        for text in texts:
            tokens = self._tokenize(text)
            for token in tokens:
                if token not in self._vocab:
                    self._vocab[token] = len(self._vocab)
        return [self._build_vector(self._tokenize(t)) for t in texts]
