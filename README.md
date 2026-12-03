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
- Typed, persistent associations with edge strength and activation metadata.
- Bounded spreading activation across the memory graph.
- Namespace-isolated graph snapshots for visualization.
- Bounded automatic association discovery using embedding cosine or token similarity.
- Hebbian-style reinforcement for existing edges whose endpoints co-activate.
- Incremental half-life decay for inactive associations.
- Deterministic, bounded memory replay and a combined maintenance cycle.
- Association quality audits with explainable warning reasons.
- Explicit low-quality edge pruning with dry-run and confirmation safeguards.
- Candidate contradiction detection for human review; no automatic fact overwrites.
- Visualization-ready graph snapshots with node degree and graph statistics.
- Built-in interactive graph explorer with node dragging, zoom, edge weights, and memory details (`/graph`).
- Provenance-aware confidence scores, source reliability, and supporting/challenging evidence history.
- Confidence-weighted recall ranking.
- Context- and time-aware conflict candidates, including polarity and numeric-value mismatches.
- Indexed normalized duplicate detection, bounded lexical candidate retrieval, and batched graph traversal queries.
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
    confidence=0.85,
    source_reliability=0.95,
    source="official architecture decision",
    tags=["architecture"],
)
# Record supporting or challenging evidence; challenges do not delete the memory.
memory.record_evidence(fact.id, namespace="agent:alpha", supports=True, source_reliability=0.9)
matches = memory.recall("What database does the project use?", namespace="agent:alpha")
print(matches[0].content)

# Associative graph retrieval
project = memory.remember("The project exposes a REST API", namespace="agent:alpha")
memory.associate(fact.id, project.id, namespace="agent:alpha", strength=0.85, relation_type="uses")
activated = memory.activate("What is the project architecture?", namespace="agent:alpha", seed_limit=1, max_hops=2)
print([item.to_dict() for item in activated])
print(memory.graph(namespace="agent:alpha"))  # nodes, edges, degrees, and graph stats
print(memory.audit_associations(namespace="agent:alpha"))
print(memory.find_conflicts(namespace="agent:alpha"))  # review candidates only
# Preview only; actual edge deletion needs dry_run=False and confirm=True.
print(memory.prune_associations(namespace="agent:alpha"))

# Explicit graph learning and maintenance (safe, bounded operations)
print(memory.discover_associations(namespace="agent:alpha", min_similarity=0.45))
print(memory.replay(namespace="agent:alpha", max_memories=50))
print(memory.decay_associations(namespace="agent:alpha", half_life_days=180))
# Or run replay + decay + consolidation together:
print(memory.sleep_cycle(namespace="agent:alpha"))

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

Default address: `http://127.0.0.1:8000`. Interactive docs: `/docs`. Interactive memory graph: `http://127.0.0.1:8000/graph`.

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

### Graph REST endpoints

- `POST /v1/activate` — recall seed memories and spread activation through associations.
- `GET /v1/graph` — return a bounded visualization-ready node/edge snapshot and graph statistics.
- `POST /v1/associations/audit` — report weak or suspicious links without changing data.
- `POST /v1/associations/prune` — preview or explicitly confirm low-quality edge removal.
- `POST /v1/conflicts/scan` — find context/time-aware polarity or numeric conflict candidates for review.
- `POST /v1/memories/{memory_id}/evidence` — record supporting or challenging evidence with source reliability.
- `POST /v1/associations/discover` — discover similar memories and create typed edges.
- `POST /v1/associations/decay` — apply incremental edge half-life decay.
- `POST /v1/replay` — replay important memories and strengthen existing links.
- `POST /v1/sleep-cycle` — run replay, decay, and consolidation in sequence.

## MCP server

Start with:

```bash
neuromem-mcp
```

The stdio server exposes tools: `remember`, `recall`, `list_memories`, `associate`, `related`, `activate`, `memory_graph`, `discover_associations`, `decay_associations`, `replay`, `sleep_cycle`, `audit_associations`, `prune_associations`, `find_conflicts`, `record_evidence`, `consolidate`, and `forget`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `NEUROMEM_DB` | `neuromem.db` | SQLite database path |
| `NEUROMEM_HOST` | `127.0.0.1` | REST bind address |
| `NEUROMEM_PORT` | `8000` | REST port |

## Current limitations

The default retrieval mode is lexical, not semantic. True semantic ranking requires an explicitly configured embedding provider. The consolidation rule is deliberately conservative and promotes high-importance episodic traces. The maintenance cycle is a deterministic engineering heuristic, not a neuroscience-validated sleep model. Automatic discovery is bounded and uses token overlap unless embeddings are configured; Hebbian-style reinforcement only adjusts existing edges whose endpoints co-activate. Conflict scanning is a conservative polarity heuristic and returns candidates for human review; it does not establish logical contradiction or overwrite facts. Edge pruning is explicit and requires confirmation. The built-in graph explorer is a lightweight visualization rather than a full force-directed graph editor. Conflict detection remains heuristic and returns candidates for human review. Production authentication remains future work.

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
