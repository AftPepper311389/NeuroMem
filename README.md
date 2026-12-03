# NeuroMem

**Biologically Inspired AI Memory Infrastructure**

NeuroMem is a model-agnostic persistent memory engine inspired by human memory systems. The same core is exposed through three interfaces: Python SDK, MCP server, and REST API.

> NeuroMem is an engineering architecture inspired by neuroscience, not a claim to reproduce biological cognition.

## Interfaces

- **Python SDK** — embed memory directly in Python agents.
- **MCP Server** — expose memory operations to MCP-compatible AI clients.
- **REST API** — integrate from any language over HTTP.

## Memory model

| Layer | Purpose |
|---|---|
| Working | Temporary context for an active task |
| Episodic | Events and experiences |
| Semantic | Consolidated facts and knowledge |
| Procedural | Instructions, workflows, and skills |

Memory records include namespace, importance, source, tags, metadata, timestamps, and an optional embedding vector.

## Features

- Persistent SQLite storage with additive schema migration.
- Duplicate reinforcement and importance scoring.
- Lexical retrieval with recency and importance weighting.
- Optional semantic vector retrieval through a pluggable embedding provider.
- Explicit associations between memories.
- Basic consolidation of high-importance episodic memories.
- Configurable decay ranking and explicit forgetting.
- Namespace isolation for users, agents, and projects.

## Install

Python 3.10+:

```bash
pip install -e ".[api,mcp]"
```

For local sentence-transformer embeddings:

```bash
pip install -e ".[embeddings]"
```

The embedding model is loaded only when explicitly configured; NeuroMem does not download a model by default.

## Python SDK

```python
from neuromem import NeuroMem, SentenceTransformerProvider

# Lightweight lexical mode; no ML model required.
memory = NeuroMem("neuromem.db")
fact = memory.remember(
    "The project uses Python and SQLite.",
    namespace="agent:alpha",
    memory_type="semantic",
    importance=0.9,
    tags=["architecture"],
)
matches = memory.recall("What database does the project use?", namespace="agent:alpha")
print(matches[0].content)

# Optional semantic mode:
semantic_memory = NeuroMem(
    "semantic.db",
    embedding_provider=SentenceTransformerProvider(),
)
semantic_memory.remember("A feline is sleeping.")
print(semantic_memory.recall("A cat is resting."))
```

## REST API

Start:

```bash
neuromem-api
```

Default address: `http://127.0.0.1:8000`. Interactive docs: `/docs`.

Store a semantic memory:

```bash
curl -X POST http://127.0.0.1:8000/v1/memories \
  -H "Content-Type: application/json" \
  -d '{"content":"Project uses SQLite","namespace":"default","memory_type":"semantic","importance":0.9}'
```

Recall:

```bash
curl -X POST http://127.0.0.1:8000/v1/recall \
  -H "Content-Type: application/json" \
  -d '{"query":"Which database is used?","namespace":"default","limit":5}'
```

## MCP server

Start with:

```bash
neuromem-mcp
```

The stdio server exposes tools: `remember`, `recall`, `list_memories`, `associate`, `related`, `consolidate`, and `forget`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `NEUROMEM_DB` | `neuromem.db` | SQLite database path |
| `NEUROMEM_HOST` | `127.0.0.1` | REST bind address |
| `NEUROMEM_PORT` | `8000` | REST port |

## Current limitations

The default retrieval mode is lexical, not semantic. True semantic ranking requires an explicitly configured embedding provider. The initial consolidation rule is deliberately conservative and promotes high-importance episodic traces; it is not yet a neuroscience-validated sleep or replay algorithm. Working-memory capacity policies, automated conflict resolution, graph spreading activation, and production authentication are planned future work.

## Security

- Keep REST bound to localhost unless deployed behind authentication and TLS.
- Treat stored memory as potentially sensitive.
- Use a separate namespace per user or agent.
- Deletion affects the NeuroMem database, not external logs, exports, or backups.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

## License

MIT
