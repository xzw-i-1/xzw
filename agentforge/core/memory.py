from __future__ import annotations

import json
import logging
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class MemoryItem:
    role: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryItem":
        return cls(
            role=data["role"],
            content=data["content"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=data.get("metadata", {}),
        )


class BaseMemory(ABC):
    @abstractmethod
    async def add(self, item: MemoryItem) -> None:
        ...

    @abstractmethod
    async def get_recent(self, n: int = 10) -> list[MemoryItem]:
        ...

    @abstractmethod
    async def clear(self) -> None:
        ...

    @abstractmethod
    async def search(self, query: str, n: int = 5) -> list[MemoryItem]:
        ...


class ShortTermMemory(BaseMemory):
    def __init__(self, window: int = 20) -> None:
        self._items: list[MemoryItem] = []
        self._window = window

    async def add(self, item: MemoryItem) -> None:
        self._items.append(item)
        if len(self._items) > self._window:
            self._items = self._items[-self._window:]

    async def get_recent(self, n: int = 10) -> list[MemoryItem]:
        return self._items[-n:]

    async def clear(self) -> None:
        self._items.clear()

    async def search(self, query: str, n: int = 5) -> list[MemoryItem]:
        query_lower = query.lower()
        scored = []
        for item in self._items:
            score = 0
            if query_lower in item.content.lower():
                score += 1
            for val in item.metadata.values():
                if isinstance(val, str) and query_lower in val.lower():
                    score += 0.5
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:n]]

    def __len__(self) -> int:
        return len(self._items)

    def to_messages(self) -> list[dict[str, str]]:
        return [{"role": item.role, "content": item.content} for item in self._items]


class WorkingMemory(BaseMemory):
    def __init__(self) -> None:
        self._items: dict[str, Any] = {}

    async def set(self, key: str, value: Any) -> None:
        self._items[key] = value

    async def get(self, key: str, default: Any = None) -> Any:
        return self._items.get(key, default)

    async def add(self, item: MemoryItem) -> None:
        if item.role == "system":
            await self.set("_last_system", item.content)
        await self.set(f"_{item.role}_{datetime.now().timestamp()}", item.to_dict())

    async def get_recent(self, n: int = 10) -> list[MemoryItem]:
        items = [v for k, v in self._items.items() if isinstance(v, dict) and "role" in v]
        return [MemoryItem.from_dict(i) for i in items[-n:]]

    async def clear(self) -> None:
        self._items.clear()

    async def search(self, query: str, n: int = 5) -> list[MemoryItem]:
        query_lower = query.lower()
        results = []
        for v in self._items.values():
            if isinstance(v, dict) and "role" in v:
                content = v.get("content", "")
                if query_lower in content.lower():
                    results.append(MemoryItem.from_dict(v))
        return results[:n]


class LongTermMemory(BaseMemory):
    def __init__(self, db_path: str = "agentforge_data/memory.db") -> None:
        self._db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}'
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_timestamp
                ON memories(timestamp DESC)
            """)
            conn.commit()

    async def add(self, item: MemoryItem) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                "INSERT INTO memories (role, content, timestamp, metadata) VALUES (?, ?, ?, ?)",
                (item.role, item.content, item.timestamp.isoformat(), json.dumps(item.metadata)),
            )
            conn.commit()

    async def add_many(self, items: list[MemoryItem]) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.executemany(
                "INSERT INTO memories (role, content, timestamp, metadata) VALUES (?, ?, ?, ?)",
                [(i.role, i.content, i.timestamp.isoformat(), json.dumps(i.metadata)) for i in items],
            )
            conn.commit()

    async def get_recent(self, n: int = 10) -> list[MemoryItem]:
        with sqlite3.connect(self._db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM memories ORDER BY timestamp DESC LIMIT ?", (n,)
            ).fetchall()
            return [self._row_to_item(row) for row in rows]

    async def clear(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("DELETE FROM memories")
            conn.commit()

    async def search(self, query: str, n: int = 5) -> list[MemoryItem]:
        with sqlite3.connect(self._db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM memories WHERE content LIKE ? ORDER BY timestamp DESC LIMIT ?",
                (f"%{query}%", n),
            ).fetchall()
            return [self._row_to_item(row) for row in rows]

    async def count(self) -> int:
        with sqlite3.connect(self._db_path) as conn:
            return conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    async def delete_old(self, days: int = 30) -> int:
        from datetime import timedelta
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        with sqlite3.connect(self._db_path) as conn:
            result = conn.execute("DELETE FROM memories WHERE timestamp < ?", (cutoff,))
            conn.commit()
            return result.rowcount

    def _row_to_item(self, row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            role=row["role"],
            content=row["content"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        )
