"""The unified NeuroMem memory engine."""
from datetime import datetime, timezone
import math
import os
import re

from .embeddings import EmbeddingProvider, cosine_similarity
from .models import Memory, MemoryResult, utc_now
from .storage import SQLiteStore

MEMORY_TYPES = {"working", "episodic", "semantic", "procedural"}


def _tokens(value: str) -> set[str]:
    return {t for t in re.findall(r"[\w'-]+", value.lower()) if len(t) > 1}


class NeuroMem:
    """SQLite-backed memory engine shared by the SDK, MCP server, and REST API."""

    def __init__(self, db_path: str | None = None, *, decay_half_life_days: float = 90.0,
                 embedding_provider: EmbeddingProvider | None = None):
        self.store = SQLiteStore(db_path or os.getenv("NEUROMEM_DB", "neuromem.db"))
        self.decay_half_life_days = max(float(decay_half_life_days), 0.001)
        self.embedding_provider = embedding_provider

    def remember(self, content: str, *, namespace: str = "default",
                 importance: float = 0.5, source: str | None = None,
                 tags: list[str] | None = None, metadata: dict | None = None,
                 memory_type: str = "episodic") -> Memory:
        if not content or not content.strip():
            raise ValueError("Memory content must not be empty")
        if not namespace or not namespace.strip():
            raise ValueError("Namespace must not be empty")
        if memory_type not in MEMORY_TYPES:
            raise ValueError(f"memory_type must be one of: {', '.join(sorted(MEMORY_TYPES))}")
        importance = min(1.0, max(0.0, float(importance)))
        normalized = " ".join(content.split()).casefold()
        # Reinforce an identical trace instead of creating unbounded duplicates.
        for row in self.store.list(namespace, limit=500):
            if " ".join(row["content"].split()).casefold() == normalized:
                existing = Memory.from_row(row)
                existing.importance = min(1.0, existing.importance + importance * 0.15)
                existing.updated_at = utc_now()
                existing.tags = sorted(set(existing.tags) | set(tags or []))
                existing.metadata.update(metadata or {})
                existing.source = source or existing.source
                if memory_type != "episodic":
                    existing.memory_type = memory_type
                if self.embedding_provider and not existing.embedding:
                    existing.embedding = self.embedding_provider.embed(existing.content)
                self.store.save(existing)
                return existing
        embedding = self.embedding_provider.embed(content.strip()) if self.embedding_provider else None
        item = Memory(content=content.strip(), namespace=namespace, importance=importance,
                      source=source, tags=sorted(set(tags or [])), metadata=metadata or {},
                      memory_type=memory_type, embedding=embedding)
        self.store.save(item)
        return item

    def get(self, memory_id: str, *, namespace: str = "default") -> Memory | None:
        row = self.store.get(memory_id)
        if row is None or row["namespace"] != namespace:
            return None
        return Memory.from_row(row)

    def recall(self, query: str, *, namespace: str = "default", limit: int = 10,
               min_score: float = 0.0, memory_type: str | None = None) -> list[MemoryResult]:
        if memory_type and memory_type not in MEMORY_TYPES:
            raise ValueError(f"memory_type must be one of: {', '.join(sorted(MEMORY_TYPES))}")
        query_terms = _tokens(query)
        query_vector = self.embedding_provider.embed(query) if self.embedding_provider and query.strip() else None
        now = datetime.now(timezone.utc)
        results = []
        for row in self.store.list(namespace, limit=5000, memory_type=memory_type):
            item = Memory.from_row(row)
            terms = _tokens(item.content + " " + " ".join(item.tags))
            overlap = len(query_terms & terms) / max(1, len(query_terms))
            phrase = float(bool(query.strip()) and query.casefold() in item.content.casefold())
            semantic = cosine_similarity(query_vector, item.embedding) if query_vector else 0.0
            try:
                age = max(0.0, (now - datetime.fromisoformat(item.updated_at)).total_seconds() / 86400)
            except ValueError:
                age = 0.0
            recency = math.pow(0.5, age / self.decay_half_life_days)
            if query_vector:
                score = 0.35 * overlap + 0.10 * phrase + 0.35 * semantic + 0.12 * item.importance + 0.08 * recency
            else:
                score = 0.55 * overlap + 0.15 * phrase + 0.20 * item.importance + 0.10 * recency
            if score >= min_score:
                results.append(MemoryResult(item, round(score, 6)))
        results.sort(key=lambda result: result.score, reverse=True)
        return results[:max(1, min(int(limit), 100))]

    def list_memories(self, *, namespace: str = "default", limit: int = 100,
                      memory_type: str | None = None) -> list[Memory]:
        if memory_type and memory_type not in MEMORY_TYPES:
            raise ValueError(f"memory_type must be one of: {', '.join(sorted(MEMORY_TYPES))}")
        rows = self.store.list(namespace, max(1, min(limit, 1000)), memory_type=memory_type)
        return [Memory.from_row(row) for row in rows]

    def consolidate(self, *, namespace: str = "default", max_items: int = 500) -> dict:
        """Promote high-importance episodic traces; original content is preserved."""
        items = self.list_memories(namespace=namespace, limit=max(1, min(max_items, 1000)))
        promoted = 0
        for item in items:
            if item.memory_type == "episodic" and item.importance >= 0.8:
                item.memory_type = "semantic"
                item.updated_at = utc_now()
                self.store.save(item)
                promoted += 1
        return {"examined": len(items), "promoted": promoted}

    def associate(self, source_id: str, target_id: str, *, namespace: str = "default",
                  strength: float = 0.5, relation_type: str = "related") -> bool:
        source, target = self.get(source_id, namespace=namespace), self.get(target_id, namespace=namespace)
        if not source or not target:
            return False
        if source_id == target_id:
            raise ValueError("A memory cannot be associated with itself")
        if not relation_type or not relation_type.strip():
            raise ValueError("relation_type must not be empty")
        self.store.add_association(source_id, target_id, min(1.0, max(0.0, float(strength))),
                                   utc_now(), relation_type.strip())
        return True

    def related(self, memory_id: str, *, namespace: str = "default") -> list[dict]:
        if not self.get(memory_id, namespace=namespace):
            return []
        output = []
        for edge in self.store.associations(memory_id):
            other_id = edge["target_id"] if edge["source_id"] == memory_id else edge["source_id"]
            other = self.get(other_id, namespace=namespace)
            if other:
                output.append({"memory": other.to_dict(), "strength": edge["strength"],
                               "relation_type": edge["relation_type"],
                               "activation_count": edge["activation_count"]})
        return output


    def activate(self, query: str, *, namespace: str = "default", limit: int = 10,
                 seed_limit: int = 5, max_hops: int = 2, decay: float = 0.65,
                 threshold: float = 0.05, activation_weight: float = 0.35) -> list[MemoryResult]:
        """Recall seed memories, then spread activation over their association graph.

        Propagation is bounded, namespace-scoped, cycle-safe, and uses the strongest
        activation path to each node. Edge activation counters are updated once per
        traversal, not once per possible path.
        """
        max_hops = max(0, min(int(max_hops), 5))
        seed_limit = max(1, min(int(seed_limit), 50))
        limit = max(1, min(int(limit), 100))
        decay = min(1.0, max(0.0, float(decay)))
        threshold = max(0.0, float(threshold))
        activation_weight = min(1.0, max(0.0, float(activation_weight)))

        seeds = self.recall(query, namespace=namespace, limit=seed_limit)
        # Avoid treating every recent/high-importance record as a query seed.
        # Require lexical evidence, an exact phrase, or a meaningful vector match.
        if query.strip():
            query_terms = _tokens(query)
            query_vector = self.embedding_provider.embed(query) if self.embedding_provider else None
            seeds = [
                result for result in seeds
                if (query.casefold() in result.memory.content.casefold()
                    or bool(query_terms & _tokens(result.memory.content + " " + " ".join(result.memory.tags)))
                    or (query_vector is not None
                        and cosine_similarity(query_vector, result.memory.embedding) >= 0.25))
            ]
        activations: dict[str, float] = {item.memory.id: max(0.01, item.score) for item in seeds}
        best_by_id: dict[str, MemoryResult] = {item.memory.id: item for item in seeds}
        frontier = [(item.memory.id, activations[item.memory.id]) for item in seeds]
        visited_edges: set[tuple[str, str]] = set()

        for depth in range(max_hops):
            next_frontier: list[tuple[str, float]] = []
            for current_id, current_activation in frontier:
                for edge in self.store.associations(current_id):
                    source_id, target_id = edge["source_id"], edge["target_id"]
                    other_id = target_id if source_id == current_id else source_id
                    edge_key = (min(source_id, target_id), max(source_id, target_id))
                    other = self.get(other_id, namespace=namespace)
                    if other is None:
                        continue
                    propagated = current_activation * float(edge["strength"]) * decay
                    if propagated >= threshold and edge_key not in visited_edges:
                        visited_edges.add(edge_key)
                        self.store.activate_association(source_id, target_id, utc_now())
                    if propagated < threshold or propagated <= activations.get(other_id, 0.0):
                        continue
                    activations[other_id] = min(1.0, propagated)
                    base = next((r.score for r in seeds if r.memory.id == other_id), 0.0)
                    combined = min(1.0, base + activation_weight * activations[other_id])
                    best_by_id[other_id] = MemoryResult(other, round(combined, 6))
                    next_frontier.append((other_id, activations[other_id]))
            frontier = next_frontier
            if not frontier:
                break

        for seed in seeds:
            activation = activations.get(seed.memory.id, 0.0)
            best_by_id[seed.memory.id] = MemoryResult(
                seed.memory, round(min(1.0, seed.score + activation_weight * activation), 6)
            )
        return sorted(best_by_id.values(), key=lambda result: result.score, reverse=True)[:limit]

    def graph(self, *, namespace: str = "default", limit: int = 500) -> dict:
        """Return a bounded, namespace-isolated node/edge snapshot for visualization."""
        limit = max(1, min(int(limit), 2000))
        nodes, edges = self.store.graph(namespace, limit)
        return {
            "nodes": [{"id": row["id"], "content": row["content"],
                       "memory_type": row["memory_type"], "importance": row["importance"]}
                      for row in nodes],
            "edges": [{"source": row["source_id"], "target": row["target_id"],
                       "strength": row["strength"], "relation_type": row["relation_type"],
                       "activation_count": row["activation_count"],
                       "last_activated_at": row["last_activated_at"]}
                      for row in edges],
        }

    def forget(self, memory_id: str, *, namespace: str = "default") -> bool:
        return self.store.delete(memory_id, namespace)

    def prune(self, *, namespace: str = "default", threshold: float = 0.05,
              older_than_days: float = 365.0) -> int:
        now, removed = datetime.now(timezone.utc), 0
        for item in self.list_memories(namespace=namespace, limit=1000):
            try:
                age = (now - datetime.fromisoformat(item.updated_at)).total_seconds() / 86400
            except ValueError:
                continue
            effective = item.importance * math.pow(0.5, max(0, age) / self.decay_half_life_days)
            if age >= older_than_days and effective < threshold:
                removed += int(self.forget(item.id, namespace=namespace))
        return removed
