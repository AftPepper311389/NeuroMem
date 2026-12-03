"""Data models used by the NeuroMem core."""
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
import json
import uuid


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Memory:
    content: str
    namespace: str = "default"
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    importance: float = 0.5
    confidence: float = 0.5
    source_reliability: float = 0.5
    confirmation_count: int = 0
    memory_type: str = "episodic"
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    source: str | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None

    def to_dict(self, *, include_embedding: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not include_embedding:
            data.pop("embedding", None)
        return data

    @classmethod
    def from_row(cls, row: Any) -> "Memory":
        keys = set(row.keys())
        return cls(
            id=row["id"], content=row["content"], namespace=row["namespace"],
            importance=row["importance"],
            confidence=row["confidence"] if "confidence" in keys else 0.5,
            source_reliability=row["source_reliability"] if "source_reliability" in keys else 0.5,
            confirmation_count=row["confirmation_count"] if "confirmation_count" in keys else 0,
            memory_type=row["memory_type"] if "memory_type" in keys else "episodic",
            created_at=row["created_at"], updated_at=row["updated_at"],
            source=row["source"], tags=json.loads(row["tags"] or "[]"),
            metadata=json.loads(row["metadata"] or "{}"),
            embedding=json.loads(row["embedding"]) if "embedding" in keys and row["embedding"] else None,
        )


@dataclass
class MemoryResult:
    memory: Memory
    score: float

    @property
    def content(self) -> str:
        return self.memory.content

    def to_dict(self) -> dict[str, Any]:
        result = self.memory.to_dict()
        result["score"] = self.score
        return result
