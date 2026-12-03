# NeuroMem

**Biologically Inspired AI Memory Infrastructure**

NeuroMem is a model-agnostic, persistent memory engine inspired by human memory systems. It exposes the same memory core through three interfaces:

- **Python SDK** — embed memory directly into Python agents and applications.
- **MCP server** — expose memory operations as tools to MCP-compatible AI clients.
- **REST API** — integrate from any language or platform over HTTP.

NeuroMem is an engineering model inspired by neuroscience, not a claim to reproduce biological cognition.

## Core capabilities

- Memory encoding with metadata, source, tags, and importance.
- Persistent storage using SQLite.
- Retrieval using lexical relevance, recency, importance, and optional embedding similarity.
- Associations between memories.
- Memory consolidation and duplicate reinforcement.
- Configurable decay and explicit forgetting.
- Namespaced memories to separate users, agents, and projects.

## Architecture

```text
AI applications
   |-- Python SDK
   |-- MCP server
   |-- REST API
          |
      Memory Core
       |   |   |
   Encoding Association Retrieval
       |   |   |
   Consolidation / Decay / Forgetting
          |
      Storage backend (SQLite)
```

## Quick start

Python 3.10+ is required.

```bash
pip install -e ".[api,mcp]"
```

### Python SDK

```python
from neuromem import NeuroMem

memory = NeuroMem("neuromem.db")
item = memory.remember(
    "The user prefers concise technical explanations.",
    namespace="assistant:default",
    importance=0.9,
    tags=["preference"],
)
results = memory.recall(
    "How should I explain technical topics?",
    namespace="assistant:default",
    limit=5,
)
for result in results:
    print(result.content, result.score)
```

### REST API

Start the API:

```bash
neuromem-api
```

The API listens on `http://127.0.0.1:8000`. Interactive documentation is available at `/docs`.

Example:

```bash
curl -X POST http://127.0.0.1:8000/v1/memories \
  -H "Content-Type: application/json" \
  -d '{"content":"Project uses Python","namespace":"default","importance":0.7}'
```

### MCP server

Run:

```bash
neuromem-mcp
```

The server uses stdio transport and exposes tools for remembering, recalling, listing, associating, and forgetting memories. Configure it in your MCP-compatible client using the command and environment appropriate to your installation.

## Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `NEUROMEM_DB` | `neuromem.db` | SQLite database path |
| `NEUROMEM_HOST` | `127.0.0.1` | REST bind address |
| `NEUROMEM_PORT` | `8000` | REST port |

## Memory lifecycle

1. **Encoding:** store an experience with namespace, source, tags, and importance.
2. **Association:** connect related memories explicitly; retrieval also uses shared tags and lexical overlap.
3. **Consolidation:** reinforce repeated content and merge its metadata rather than blindly duplicating it.
4. **Retrieval:** rank candidates using lexical relevance, importance, recency, and optional vector similarity.
5. **Decay:** reduce effective importance as memories age; decay affects ranking, not stored content.
6. **Forgetting:** explicitly delete a memory or prune memories below a configured threshold.

## Current implementation scope

The initial release provides a working SQLite-backed core, lexical retrieval, explicit associations, and optional MCP/REST interfaces. Neural embeddings and alternative storage engines are designed as extension points and are not silently simulated when unavailable.

## Security and privacy

- Keep the REST API bound to localhost unless you intentionally deploy it behind authentication and TLS.
- Treat memory content as potentially sensitive data.
- Use separate namespaces for different users or agents.
- Deletion removes the selected record from the NeuroMem database; it cannot erase copies held by external systems, logs, or backups.

## Development

```bash
pip install -e ".[dev,api,mcp]"
pytest
```

## License

MIT
