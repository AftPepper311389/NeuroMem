"""Optional MCP stdio server exposing the shared memory core."""
import os

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install NeuroMem with: pip install 'neuromem[mcp]'") from exc

from .core import NeuroMem

mcp = FastMCP("NeuroMem")
memory = NeuroMem(os.getenv("NEUROMEM_DB", "neuromem.db"))


@mcp.tool()
def remember(content: str, namespace: str = "default", importance: float = 0.5,
             source: str | None = None, tags: list[str] | None = None) -> dict:
    """Encode an experience as a persistent memory."""
    return memory.remember(content, namespace=namespace, importance=importance,
                            source=source, tags=tags).to_dict()


@mcp.tool()
def recall(query: str, namespace: str = "default", limit: int = 10) -> list[dict]:
    """Retrieve relevant memories ranked by relevance, importance, and recency."""
    return [item.to_dict() for item in memory.recall(query, namespace=namespace, limit=limit)]


@mcp.tool()
def list_memories(namespace: str = "default", limit: int = 100) -> list[dict]:
    """List recent memories in a namespace."""
    return [item.to_dict() for item in memory.list_memories(namespace=namespace, limit=limit)]


@mcp.tool()
def associate(source_id: str, target_id: str, namespace: str = "default",
              strength: float = 0.5) -> dict:
    """Create a bidirectional association between two memories."""
    return {"associated": memory.associate(source_id, target_id,
                                            namespace=namespace, strength=strength)}


@mcp.tool()
def related(memory_id: str, namespace: str = "default") -> list[dict]:
    """Retrieve memories explicitly associated with a memory."""
    return memory.related(memory_id, namespace=namespace)


@mcp.tool()
def forget(memory_id: str, namespace: str = "default") -> dict:
    """Permanently delete a memory from the configured NeuroMem database."""
    return {"deleted": memory.forget(memory_id, namespace=namespace)}


def run():
    mcp.run(transport="stdio")
