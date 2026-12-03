"""The unified NeuroMem memory engine."""
from datetime import datetime, timezone
import math
import os
import re

from .models import Memory, MemoryResult, utc_now
from .storage import SQLiteStore


def _tokens(value: str) -> set[str]:
    return {t for t in re.findall(r"[\w'-]+", value.lower()) if len(t) > 1}


class NeuroMem:
    """SQLite-backed memory engine shared by the SDK, MCP server, and REST API."""

    def __init__(self, db_path: str | None = None, *, decay_half_life_days: float = 90.0):
        self.store = SQLiteStore(db_path or os.getenv("NEUROMEM_DB", "neuromem.db"))
        self.decay_half_life_days = max(float(decay_half_life_days), 0.001)

    def remember(self, content: str, *, namespace: str = "default",
                 importance: float = 0.5, source: str | None = None,
                 tags: list[str] | None = None, metadata: dict | None = None) -> Memory:
        if not content or not content.strip():
            raise ValueError("Memory content must not be empty")
        if not namespace or not namespace.strip():
            raise ValueError("Namespace must not be empty")
        importance = min(1.0, max(0.0, float(importance)))
        normalized = " ".join(content.split()).casefold()
        # Repeated experiences reinforce an existing trace within the same namespace.
        for row in self.store.list(namespace, limit=500):
            if " ".join(row["content"].split()).casefold() == normalized:
                existing = Memory.from_row(row)
                existing.importance = min(1.0, existing.importance + (importance * 0.15))
                existing.updated_at = utc_now()
                existing.tags = sorted(set(existing.tags) | set(tags or []))
                existing.metadata.update(metadata or {})
                existing.source = source or existing.source
                self.store.save(existing)
                return existing
        memory = Memory(content=content.strip(), namespace=namespace,
                        importance=importance, source=source,
                        tags=sorted(set(tags or [])), metadata=metadata or {})
        self.store.save(memory)
        return memory

    def get(self, memory_id: str, *, namespace: str = "default") -> Memory | None:
        row = self.store.get(memory_id)
        if row is None or row["namespace"] != namespace:
            return None
        return Memory.from_row(row)

    def recall(self, query: str, *, namespace: str = "default", limit: int = 10,
               min_score: float = 0.0) -> list[MemoryResult]:
        query_terms = _tokens(query)
        now = datetime.now(timezone.utc)
        results = []
        for row in self.store.list(namespace, limit=5000):
            memory = Memory.from_row(row)
            terms = _tokens(memory.content + " " + " ".join(memory.tags))
            overlap = len(query_terms & terms) / max(1, len(query_terms))
            phrase = 1.0 if query.strip() and query.casefold() in memory.content.casefold() else 0.0
            try:
                age_days = max(0.0, (now - datetime.fromisoformat(memory.updated_at)).total_seconds() / 86400)
            except ValueError:
                age_days = 0.0
            recency = math.pow(0.5, age_days / self.decay_half_life_days)
            score = (0.55 * overlap + 0.15 * phrase + 0.20 * memory.importance + 0.10 * recency)
            if score >= min_score:
                results.append(MemoryResult(memory, round(score, 6)))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:max(1, min(int(limit), 100))]

    def list_memories(self, *, namespace: str = "default", limit: int = 100) -> list[Memory]:
        return [Memory.from_row(row) for row in self.store.list(namespace, max(1, min(limit, 1000)))]

    def associate(self, source_id: str, target_id: str, *, namespace: str = "default",
                  strength: float = 0.5) -> bool:
        source = self.get(source_id, namespace=namespace)
        target = self.get(target_id, namespace=namespace)
        if not source or not target:
            return False
        if source_id == target_id:
            raise ValueError("A memory cannot be associated with itself")
        self.store.add_association(source_id, target_id,
                                   min(1.0, max(0.0, float(strength))), utc_now())
        return True

    def related(self, memory_id: str, *, namespace: str = "default") -> list[dict]:
        if not self.get(memory_id, namespace=namespace):
            return []
        related = []
        for edge in self.store.associations(memory_id):
            other_id = edge["target_id"] if edge["source_id"] == memory_id else edge["source_id"]
            other = self.get(other_id, namespace=namespace)
            if other:
                related.append({"memory": other.to_dict(), "strength": edge["strength"]})
        return related

    def forget(self, memory_id: str, *, namespace: str = "default") -> bool:
        return self.store.delete(memory_id, namespace)

    def prune(self, *, namespace: str = "default", threshold: float = 0.05,
              older_than_days: float = 365.0) -> int:
        now = datetime.now(timezone.utc)
        removed = 0
        for memory in self.list_memories(namespace=namespace, limit=1000):
            try:
                age = (now - datetime.fromisoformat(memory.updated_at)).total_seconds() / 86400
            except ValueError:
                continue
            effective = memory.importance * math.pow(0.5, max(0, age) / self.decay_half_life_days)
            if age >= older_than_days and effective < threshold:
                removed += int(self.forget(memory.id, namespace=namespace))
        return removed
