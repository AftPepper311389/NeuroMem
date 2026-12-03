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
    lowered = value.casefold()
    tokens = {token for token in re.findall(r"[a-z0-9][a-z0-9'-]*", lowered)
              if len(token) > 1}
    for chunk in re.findall(r"[\u4e00-\u9fff]+", lowered):
        if len(chunk) == 1:
            tokens.add(chunk)
        else:
            tokens.update(chunk[index:index + 2] for index in range(len(chunk) - 1))
    return tokens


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
                 memory_type: str = "episodic", confidence: float = 0.5,
                 source_reliability: float = 0.5) -> Memory:
        if not content or not content.strip():
            raise ValueError("Memory content must not be empty")
        if not namespace or not namespace.strip():
            raise ValueError("Namespace must not be empty")
        if memory_type not in MEMORY_TYPES:
            raise ValueError(f"memory_type must be one of: {', '.join(sorted(MEMORY_TYPES))}")
        importance = min(1.0, max(0.0, float(importance)))
        normalized = " ".join(content.split()).casefold()
        confidence = min(1.0, max(0.0, float(confidence)))
        source_reliability = min(1.0, max(0.0, float(source_reliability)))
        # Indexed exact-normalized lookup avoids scanning recent records on every write.
        duplicate = self.store.find_duplicate(namespace, normalized)
        if duplicate is not None:
            existing = Memory.from_row(duplicate)
            existing.importance = min(1.0, existing.importance + importance * 0.15)
            existing.confidence = max(existing.confidence, confidence)
            existing.source_reliability = max(existing.source_reliability, source_reliability)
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
                      confidence=confidence, source_reliability=source_reliability,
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
        for row in self.store.search_candidates(namespace, sorted(query_terms), limit=2000,
                                                memory_type=memory_type):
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
            trust = 0.65 * item.confidence + 0.35 * item.source_reliability
            trust = min(1.0, max(0.0, trust)) * (0.8 + 0.2 * recency)
            if query_vector:
                base_score = 0.33 * overlap + 0.10 * phrase + 0.33 * semantic + 0.12 * item.importance + 0.07 * recency
            else:
                base_score = 0.52 * overlap + 0.14 * phrase + 0.19 * item.importance + 0.10 * recency
            score = 0.88 * base_score + 0.12 * trust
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


    def record_evidence(self, memory_id: str, *, namespace: str = "default",
                        supports: bool = True, source_reliability: float = 0.7,
                        weight: float = 1.0) -> dict | None:
        """Record a provenance-weighted confirmation or challenge for a memory."""
        item = self.get(memory_id, namespace=namespace)
        if item is None:
            return None
        reliability = min(1.0, max(0.0, float(source_reliability)))
        weight = min(10.0, max(0.01, float(weight)))
        evidence_weight = reliability * weight
        target = 1.0 if supports else 0.0
        prior_weight = max(1.0, float(item.confirmation_count))
        updated = ((item.confidence * prior_weight) + target * evidence_weight) / (
            prior_weight + evidence_weight)
        count = item.confirmation_count + 1
        blended_reliability = ((item.source_reliability * prior_weight) +
                               reliability * evidence_weight) / (prior_weight + evidence_weight)
        self.store.update_confidence(memory_id, namespace, updated,
                                     blended_reliability, count)
        refreshed = self.get(memory_id, namespace=namespace)
        return refreshed.to_dict() if refreshed else None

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
        for row in self.store.related_memories(memory_id, namespace):
            other = Memory.from_row({
                key: row[key] for key in ("id", "content", "namespace", "importance",
                    "created_at", "updated_at", "source", "tags", "metadata",
                    "memory_type", "embedding", "confidence", "source_reliability",
                    "confirmation_count")
            })
            output.append({"memory": other.to_dict(), "strength": row["strength"],
                           "relation_type": row["relation_type"],
                           "activation_count": row["activation_count"]})
        return output


    def activate(self, query: str, *, namespace: str = "default", limit: int = 10,
                 seed_limit: int = 5, max_hops: int = 2, decay: float = 0.65,
                 threshold: float = 0.05, activation_weight: float = 0.35,
                 hebbian_rate: float = 0.02) -> list[MemoryResult]:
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
        hebbian_rate = min(0.25, max(0.0, float(hebbian_rate)))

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
        adjacency: dict[str, list] = {}
        for graph_edge in self.store.association_edges(namespace, 10000):
            adjacency.setdefault(graph_edge["source_id"], []).append(graph_edge)
            adjacency.setdefault(graph_edge["target_id"], []).append(graph_edge)

        for depth in range(max_hops):
            next_frontier: list[tuple[str, float]] = []
            for current_id, current_activation in frontier:
                for edge in adjacency.get(current_id, []):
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

        # Hebbian-style reinforcement: only strengthen edges whose endpoints were
        # both activated in this retrieval cycle; never invent an edge here.
        if hebbian_rate > 0:
            active_ids = sorted(activations)
            for index, left_id in enumerate(active_ids):
                for right_id in active_ids[index + 1:]:
                    self.store.reinforce_association(left_id, right_id, hebbian_rate, utc_now())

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
        degrees: dict[str, int] = {row["id"]: 0 for row in nodes}
        graph_edges = []
        for row in edges:
            degrees[row["source_id"]] = degrees.get(row["source_id"], 0) + 1
            degrees[row["target_id"]] = degrees.get(row["target_id"], 0) + 1
            graph_edges.append({
                "id": f'{row["source_id"]}:{row["target_id"]}',
                "source": row["source_id"], "target": row["target_id"],
                "strength": row["strength"], "relation_type": row["relation_type"],
                "activation_count": row["activation_count"],
                "last_activated_at": row["last_activated_at"],
            })
        graph_nodes = [{
            "id": row["id"], "content": row["content"],
            "memory_type": row["memory_type"], "importance": row["importance"],
            "confidence": row["confidence"], "degree": degrees.get(row["id"], 0),
        } for row in nodes]
        return {
            "namespace": namespace,
            "stats": {"node_count": len(graph_nodes), "edge_count": len(graph_edges),
                      "isolated_node_count": sum(1 for node in graph_nodes if node["degree"] == 0)},
            "nodes": graph_nodes,
            "edges": graph_edges,
        }


    def discover_associations(self, *, namespace: str = "default", max_items: int = 100,
                              min_similarity: float = 0.45, max_new_edges: int = 100) -> dict:
        """Create explicit 'similar_to' edges for strongly similar memories.

        Embedding cosine is preferred when both vectors exist; otherwise token Jaccard
        similarity is used. Candidate work and edge creation are strictly bounded.
        """
        max_items = max(2, min(int(max_items), 250))
        max_new_edges = max(0, min(int(max_new_edges), 500))
        min_similarity = min(1.0, max(0.0, float(min_similarity)))
        items = self.list_memories(namespace=namespace, limit=max_items)
        created = 0
        examined = 0
        for index, left in enumerate(items):
            left_terms = _tokens(left.content + " " + " ".join(left.tags))
            for right in items[index + 1:]:
                if created >= max_new_edges:
                    return {"examined_pairs": examined, "created": created, "truncated": True}
                examined += 1
                if self.store.association_between(left.id, right.id):
                    continue
                right_terms = _tokens(right.content + " " + " ".join(right.tags))
                union = left_terms | right_terms
                lexical = len(left_terms & right_terms) / len(union) if union else 0.0
                semantic = cosine_similarity(left.embedding, right.embedding)
                score = semantic if left.embedding and right.embedding else lexical
                if score < min_similarity:
                    continue
                self.store.add_association(left.id, right.id, score, utc_now(), "similar_to")
                created += 1
        return {"examined_pairs": examined, "created": created, "truncated": False}

    def decay_associations(self, *, namespace: str = "default", half_life_days: float = 180.0,
                           min_strength: float = 0.01, max_edges: int = 2000) -> dict:
        """Apply incremental half-life decay to stale graph edges in one namespace."""
        half_life_days = max(0.001, float(half_life_days))
        min_strength = min(1.0, max(0.0, float(min_strength)))
        max_edges = max(1, min(int(max_edges), 8000))
        now = datetime.now(timezone.utc)
        edges = self.store.list_associations(namespace, max_edges)
        decayed = weak_edges = 0
        for edge in edges[:max_edges]:
            stamps = ([edge["last_decay_at"], edge["last_activated_at"]]
                      if edge["last_decay_at"] else [edge["last_activated_at"], edge["created_at"]])
            parsed = []
            for stamp in stamps:
                if not stamp:
                    continue
                try:
                    value = datetime.fromisoformat(stamp)
                    if value.tzinfo is None:
                        value = value.replace(tzinfo=timezone.utc)
                    parsed.append(value)
                except (TypeError, ValueError):
                    continue
            if not parsed:
                continue
            previous = max(parsed)
            elapsed_days = max(0.0, (now - previous).total_seconds() / 86400)
            if elapsed_days <= 0:
                continue
            new_strength = float(edge["strength"]) * math.pow(0.5, elapsed_days / half_life_days)
            self.store.decay_association(edge["source_id"], edge["target_id"], new_strength, now.isoformat())
            decayed += 1
            if new_strength < min_strength:
                # Keep the edge; pruning is a separate, explicit operation.
                weak_edges += 1
        return {"examined": len(edges[:max_edges]), "decayed": decayed,
                "below_min_strength": weak_edges}

    def replay(self, *, namespace: str = "default", max_memories: int = 50,
               reinforcement: float = 0.01) -> dict:
        """Replay a bounded set of important/recent memories and reinforce existing links."""
        max_memories = max(2, min(int(max_memories), 200))
        reinforcement = min(0.1, max(0.0, float(reinforcement)))
        items = self.list_memories(namespace=namespace, limit=1000)
        items.sort(key=lambda item: (item.importance, item.updated_at), reverse=True)
        selected = {item.id for item in items[:max_memories]}
        _, edges = self.store.graph(namespace, 500)
        strengthened = 0
        if reinforcement:
            for edge in edges:
                if edge["source_id"] in selected and edge["target_id"] in selected:
                    strengthened += int(self.store.reinforce_association(
                        edge["source_id"], edge["target_id"], reinforcement, utc_now()))
        return {"replayed": len(selected), "edges_strengthened": strengthened,
                "method": "importance_recency_graph_replay"}

    def sleep_cycle(self, *, namespace: str = "default", max_memories: int = 50,
                    decay_half_life_days: float = 180.0, reinforcement: float = 0.01) -> dict:
        """Run a deterministic maintenance cycle; this is not a biological sleep model."""
        replay_result = self.replay(namespace=namespace, max_memories=max_memories,
                                    reinforcement=reinforcement)
        decay_result = self.decay_associations(namespace=namespace,
                                               half_life_days=decay_half_life_days)
        consolidation_result = self.consolidate(namespace=namespace, max_items=max_memories)
        return {"replay": replay_result, "decay": decay_result,
                "consolidation": consolidation_result}


    def audit_associations(self, *, namespace: str = "default", limit: int = 2000,
                           weak_strength: float = 0.15,
                           low_similarity: float = 0.08) -> dict:
        """Score graph edges and report suspicious links without changing data."""
        limit = max(1, min(int(limit), 10000))
        weak_strength = min(1.0, max(0.0, float(weak_strength)))
        low_similarity = min(1.0, max(0.0, float(low_similarity)))
        edges = self.store.list_associations(namespace, limit)
        findings = []
        for edge in edges:
            left, right = self.get(edge["source_id"], namespace=namespace), self.get(
                edge["target_id"], namespace=namespace)
            if left is None or right is None:
                continue
            left_terms = _tokens(left.content + " " + " ".join(left.tags))
            right_terms = _tokens(right.content + " " + " ".join(right.tags))
            union = left_terms | right_terms
            lexical = len(left_terms & right_terms) / len(union) if union else 0.0
            semantic = cosine_similarity(left.embedding, right.embedding)
            similarity = semantic if left.embedding and right.embedding else lexical
            reasons = []
            if float(edge["strength"]) <= weak_strength:
                reasons.append("weak_strength")
            if similarity < low_similarity:
                reasons.append("low_content_similarity")
            if int(edge["activation_count"]) == 0:
                reasons.append("never_activated")
            findings.append({
                "source": {"id": left.id, "content": left.content},
                "target": {"id": right.id, "content": right.content},
                "strength": float(edge["strength"]),
                "relation_type": edge["relation_type"],
                "activation_count": int(edge["activation_count"]),
                "similarity": round(similarity, 6),
                "quality_score": round(0.5 * float(edge["strength"]) +
                                       0.3 * similarity +
                                       0.2 * min(1.0, int(edge["activation_count"]) / 5), 6),
                "reasons": reasons,
            })
        findings.sort(key=lambda item: (item["quality_score"], item["strength"]))
        flagged = [item for item in findings if item["reasons"]]
        return {"examined": len(findings), "flagged": len(flagged),
                "healthy": len(findings) - len(flagged), "findings": flagged}

    def prune_associations(self, *, namespace: str = "default",
                           max_quality_score: float = 0.12,
                           dry_run: bool = True, confirm: bool = False,
                           limit: int = 2000) -> dict:
        """Remove only low-quality edges; deletion requires confirm=True."""
        threshold = min(1.0, max(0.0, float(max_quality_score)))
        audit = self.audit_associations(namespace=namespace, limit=limit)
        candidates = [item for item in audit["findings"]
                      if item["quality_score"] <= threshold]
        removed = 0
        if not dry_run and confirm:
            for item in candidates:
                removed += int(self.store.delete_association(
                    item["source"]["id"], item["target"]["id"]))
        return {"examined": audit["examined"], "candidates": len(candidates),
                "removed": removed, "dry_run": bool(dry_run or not confirm),
                "candidate_edges": candidates}

    def find_conflicts(self, *, namespace: str = "default",
                       max_memories: int = 200, min_subject_overlap: float = 0.5) -> dict:
        """Find reviewable conflict candidates using polarity, values, time and context."""
        max_memories = max(2, min(int(max_memories), 500))
        min_subject_overlap = min(1.0, max(0.0, float(min_subject_overlap)))
        negations = {"not", "no", "never", "without", "cannot", "can't", "isn't",
                     "aren't", "禁止", "不", "没有", "并非", "不能", "未", "不是"}
        stop = {"the", "is", "are", "was", "were", "be", "been", "being", "a",
                "an", "of", "to", "in", "on", "for", "and", "or", "with", "this",
                "that", "it", "as", "at", "by", "from", "has", "have", "had"}
        items = self.list_memories(namespace=namespace, limit=max_memories)
        candidates, skipped_context, skipped_time = [], 0, 0

        def polarity(text: str, terms: set[str]) -> bool:
            return bool(terms & negations) or any(
                marker in text.casefold() for marker in ("不", "没有", "并非", "不能", "未", "不是"))

        def interval(item: Memory):
            metadata = item.metadata or {}
            start = str(metadata.get("valid_from") or "")
            end = str(metadata.get("valid_to") or "9999-12-31")
            years = re.findall(r"\b(?:19|20)\d{2}\b", item.content)
            if years and not start:
                start, end = years[-1] + "-01-01", years[-1] + "-12-31"
            return start or "0000-01-01", end

        for index, left in enumerate(items):
            left_terms = _tokens(left.content)
            left_subject = left_terms - stop - negations
            for right in items[index + 1:]:
                right_terms = _tokens(right.content)
                right_subject = right_terms - stop - negations
                shared = left_subject & right_subject
                denominator = max(1, min(len(left_subject), len(right_subject)))
                overlap = len(shared) / denominator
                if not shared or overlap < min_subject_overlap:
                    continue
                left_meta, right_meta = left.metadata or {}, right.metadata or {}
                context_keys = ("entity", "scope", "environment", "project")
                differing = [key for key in context_keys
                             if left_meta.get(key) and right_meta.get(key)
                             and str(left_meta[key]).casefold() != str(right_meta[key]).casefold()]
                if differing:
                    skipped_context += 1
                    continue
                left_start, left_end = interval(left)
                right_start, right_end = interval(right)
                if left_end < right_start or right_end < left_start:
                    skipped_time += 1
                    continue
                conflict_type = None
                if polarity(left.content, left_terms) != polarity(right.content, right_terms):
                    conflict_type = "opposing_polarity"
                left_numbers = set(re.findall(r"(?<![a-z])\d+(?:\.\d+)?", left.content.casefold()))
                right_numbers = set(re.findall(r"(?<![a-z])\d+(?:\.\d+)?", right.content.casefold()))
                if conflict_type is None and left_numbers and right_numbers and left_numbers != right_numbers:
                    conflict_type = "numeric_value_mismatch"
                if conflict_type:
                    score = round(min(1.0, 0.55 * overlap +
                        0.25 * min(left.confidence, right.confidence) +
                        0.20 * min(left.source_reliability, right.source_reliability)), 6)
                    candidates.append({
                        "memory_a": {"id": left.id, "content": left.content,
                                     "confidence": left.confidence, "source": left.source},
                        "memory_b": {"id": right.id, "content": right.content,
                                     "confidence": right.confidence, "source": right.source},
                        "subject_overlap": round(overlap, 6),
                        "conflict_type": conflict_type,
                        "confidence": score,
                        "temporal_scope": {"a": [left_start, left_end],
                                           "b": [right_start, right_end]},
                        "context": {key: left_meta.get(key) or right_meta.get(key)
                                    for key in context_keys
                                    if left_meta.get(key) or right_meta.get(key)},
                        "reason": ("opposing_polarity_with_shared_terms" if conflict_type == "opposing_polarity" else "numeric_value_mismatch_with_shared_subject"),
                        "requires_review": True,
                    })
        return {"examined": len(items), "candidate_conflicts": len(candidates),
                "skipped_context_mismatch": skipped_context,
                "skipped_non_overlapping_time": skipped_time,
                "candidates": candidates}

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
