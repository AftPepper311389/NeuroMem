"""Optional MCP stdio server exposing the shared memory core."""
import os
try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:
    raise ImportError("Install with: pip install 'neuromem[mcp]'") from exc

from .core import NeuroMem

mcp = FastMCP("NeuroMem")
memory = NeuroMem(os.getenv("NEUROMEM_DB", "neuromem.db"))


@mcp.tool()
def remember(content: str, namespace: str = "default", importance: float = 0.5,
             source: str | None = None, tags: list[str] | None = None,
             memory_type: str = "episodic", confidence: float = 0.5,
             source_reliability: float = 0.5) -> dict:
    """Store a working, episodic, semantic, or procedural memory."""
    return memory.remember(content, namespace=namespace, importance=importance,
                           source=source, tags=tags, memory_type=memory_type,
                           confidence=confidence, source_reliability=source_reliability).to_dict()


@mcp.tool()
def recall(query: str, namespace: str = "default", limit: int = 10,
           memory_type: str | None = None) -> list[dict]:
    """Retrieve relevant memories with lexical, recency, and optional vector scoring."""
    return [item.to_dict() for item in memory.recall(query, namespace=namespace, limit=limit, memory_type=memory_type)]


@mcp.tool()
def list_memories(namespace: str = "default", limit: int = 100,
                  memory_type: str | None = None) -> list[dict]:
    """List recent memories, optionally filtered by memory type."""
    return [item.to_dict() for item in memory.list_memories(namespace=namespace, limit=limit, memory_type=memory_type)]


@mcp.tool()
def associate(source_id: str, target_id: str, namespace: str = "default", strength: float = 0.5,
              relation_type: str = "related") -> dict:
    """Create a typed association between two memories."""
    return {"associated": memory.associate(source_id, target_id, namespace=namespace,
                                           strength=strength, relation_type=relation_type)}


@mcp.tool()
def related(memory_id: str, namespace: str = "default") -> list[dict]:
    """Retrieve memories explicitly associated with a memory."""
    return memory.related(memory_id, namespace=namespace)


@mcp.tool()
def activate(query: str, namespace: str = "default", limit: int = 10,
             seed_limit: int = 5, max_hops: int = 2, decay: float = 0.65,
             threshold: float = 0.05) -> list[dict]:
    """Recall seed memories and spread activation through their association network."""
    return [item.to_dict() for item in memory.activate(
        query, namespace=namespace, limit=limit, seed_limit=seed_limit,
        max_hops=max_hops, decay=decay, threshold=threshold)]


@mcp.tool()
def memory_graph(namespace: str = "default", limit: int = 500) -> dict:
    """Return a bounded node-and-edge graph snapshot for visualization."""
    return memory.graph(namespace=namespace, limit=limit)



@mcp.tool()
def discover_associations(namespace: str = "default", max_items: int = 100,
                          min_similarity: float = 0.45, max_new_edges: int = 100) -> dict:
    """Discover and store bounded high-similarity memory links."""
    return memory.discover_associations(namespace=namespace, max_items=max_items,
                                        min_similarity=min_similarity, max_new_edges=max_new_edges)


@mcp.tool()
def decay_associations(namespace: str = "default", half_life_days: float = 180.0,
                       min_strength: float = 0.01, max_edges: int = 2000) -> dict:
    """Apply incremental time-based decay to association strengths."""
    return memory.decay_associations(namespace=namespace, half_life_days=half_life_days,
                                     min_strength=min_strength, max_edges=max_edges)


@mcp.tool()
def replay(namespace: str = "default", max_memories: int = 50,
           reinforcement: float = 0.01) -> dict:
    """Replay important/recent memories and reinforce existing graph links."""
    return memory.replay(namespace=namespace, max_memories=max_memories,
                         reinforcement=reinforcement)


@mcp.tool()
def sleep_cycle(namespace: str = "default", max_memories: int = 50,
                decay_half_life_days: float = 180.0, reinforcement: float = 0.01) -> dict:
    """Run bounded replay, edge decay, and memory consolidation maintenance."""
    return memory.sleep_cycle(namespace=namespace, max_memories=max_memories,
                              decay_half_life_days=decay_half_life_days,
                              reinforcement=reinforcement)



@mcp.tool()
def audit_associations(namespace: str = "default", limit: int = 2000,
                       weak_strength: float = 0.15, low_similarity: float = 0.08) -> dict:
    """Audit graph edges and report weak or low-similarity links without modifying data."""
    return memory.audit_associations(namespace=namespace, limit=limit,
                                     weak_strength=weak_strength,
                                     low_similarity=low_similarity)


@mcp.tool()
def prune_associations(namespace: str = "default", max_quality_score: float = 0.12,
                       dry_run: bool = True, confirm: bool = False,
                       limit: int = 2000) -> dict:
    """Preview low-quality edge removal; actual deletion requires dry_run=False and confirm=True."""
    return memory.prune_associations(namespace=namespace,
                                     max_quality_score=max_quality_score,
                                     dry_run=dry_run, confirm=confirm, limit=limit)



@mcp.tool()
def record_evidence(memory_id: str, namespace: str = "default", supports: bool = True,
                    source_reliability: float = 0.7, weight: float = 1.0) -> dict:
    """Record a supporting or challenging evidence item for a memory."""
    result = memory.record_evidence(memory_id, namespace=namespace, supports=supports,
                                    source_reliability=source_reliability, weight=weight)
    return result or {"error": "Memory not found"}


@mcp.tool()
def find_conflicts(namespace: str = "default", max_memories: int = 200,
                   min_subject_overlap: float = 0.5) -> dict:
    """Find possible opposing-polarity memory pairs for human review."""
    return memory.find_conflicts(namespace=namespace, max_memories=max_memories,
                                 min_subject_overlap=min_subject_overlap)


@mcp.tool()
def consolidate(namespace: str = "default", max_items: int = 500) -> dict:
    """Promote high-importance episodic traces into semantic memory."""
    return memory.consolidate(namespace=namespace, max_items=max_items)


@mcp.tool()
def forget(memory_id: str, namespace: str = "default") -> dict:
    """Permanently delete a memory."""
    return {"deleted": memory.forget(memory_id, namespace=namespace)}


def run():
    mcp.run(transport="stdio")
