"""Vector store for RAG system. Uses numpy-based cosine similarity."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Document:
    id: str = ""
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None
    score: float = 0.0


class VectorStore:
    """Simple vector store using cosine similarity search."""

    def __init__(self, dimension: int = 1536, db_path: str = "agentforge_data/vector_store.db") -> None:
        self.dimension = dimension
        self.db_path = db_path
        self._lock = threading.Lock()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}',
                    embedding TEXT NOT NULL
                )
            """)
            conn.commit()

    def add(self, doc: Document) -> str:
        if not doc.id:
            import uuid
            doc.id = uuid.uuid4().hex[:16]
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO documents (id, content, metadata, embedding) VALUES (?, ?, ?, ?)",
                (doc.id, doc.content, json.dumps(doc.metadata), json.dumps(doc.embedding)),
            )
            conn.commit()
        logger.debug("Added document: %s", doc.id[:12])
        return doc.id

    def add_many(self, docs: list[Document]) -> list[str]:
        ids = []
        with self._lock, sqlite3.connect(self.db_path) as conn:
            for doc in docs:
                if not doc.id:
                    import uuid
                    doc.id = uuid.uuid4().hex[:16]
                ids.append(doc.id)
                conn.execute(
                    "INSERT OR REPLACE INTO documents (id, content, metadata, embedding) VALUES (?, ?, ?, ?)",
                    (doc.id, doc.content, json.dumps(doc.metadata), json.dumps(doc.embedding)),
                )
            conn.commit()
        logger.info("Added %d documents", len(docs))
        return ids

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[Document]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT id, content, metadata, embedding FROM documents").fetchall()

        results: list[Document] = []
        for row in rows:
            emb = json.loads(row["embedding"])
            score = self._cosine_similarity(query_embedding, emb)
            if score < 0.1:
                continue
            results.append(Document(
                id=row["id"],
                content=row["content"],
                metadata=json.loads(row["metadata"]),
                score=score,
            ))

        results.sort(key=lambda d: d.score, reverse=True)
        return results[:top_k]

    def count(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    def delete(self, doc_id: str) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            conn.commit()

    def clear(self) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM documents")
            conn.commit()

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
