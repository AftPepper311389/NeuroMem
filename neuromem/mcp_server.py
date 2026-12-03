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
             memory_type: str = "episodic") -> dict:
    """Store a working, episodic, semantic, or procedural memory."""
    return memory.remember(content, namespace=namespace, importance=importance,
                           source=source, tags=tags, memory_type=memory_type).to_dict()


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
def associate(source_id: str, target_id: str, namespace: str = "default", strength: float = 0.5) -> dict:
    """Create an association between two memories."""
    return {"associated": memory.associate(source_id, target_id, namespace=namespace, strength=strength)}


@mcp.tool()
def related(memory_id: str, namespace: str = "default") -> list[dict]:
    """Retrieve memories explicitly associated with a memory."""
    return memory.related(memory_id, namespace=namespace)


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
