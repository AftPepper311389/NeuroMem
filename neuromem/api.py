"""Optional FastAPI interface."""
import os
from pathlib import Path
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field
except ImportError as exc:
    raise ImportError("Install with: pip install 'neuromem[api]'") from exc

from .core import MEMORY_TYPES, NeuroMem

app = FastAPI(title="NeuroMem API", version="0.6.0")
memory = NeuroMem()


class RememberRequest(BaseModel):
    content: str = Field(min_length=1)
    namespace: str = "default"
    importance: float = Field(default=0.5, ge=0, le=1)
    source: str | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
    memory_type: str = "episodic"
    confidence: float = Field(default=0.5, ge=0, le=1)
    source_reliability: float = Field(default=0.5, ge=0, le=1)


class RecallRequest(BaseModel):
    query: str
    namespace: str = "default"
    limit: int = Field(default=10, ge=1, le=100)
    min_score: float = Field(default=0, ge=0)
    memory_type: str | None = None


class AssociateRequest(BaseModel):
    source_id: str
    target_id: str
    namespace: str = "default"
    strength: float = Field(default=0.5, ge=0, le=1)
    relation_type: str = "related"


class GraphMaintenanceRequest(BaseModel):
    namespace: str = "default"
    max_memories: int = Field(default=50, ge=2, le=200)
    reinforcement: float = Field(default=0.01, ge=0, le=0.1)


class AssociationDiscoveryRequest(BaseModel):
    namespace: str = "default"
    max_items: int = Field(default=100, ge=2, le=250)
    min_similarity: float = Field(default=0.45, ge=0, le=1)
    max_new_edges: int = Field(default=100, ge=0, le=500)


class AssociationDecayRequest(BaseModel):
    namespace: str = "default"
    half_life_days: float = Field(default=180, gt=0)
    min_strength: float = Field(default=0.01, ge=0, le=1)
    max_edges: int = Field(default=2000, ge=1, le=8000)


class SleepCycleRequest(BaseModel):
    namespace: str = "default"
    max_memories: int = Field(default=50, ge=2, le=200)
    decay_half_life_days: float = Field(default=180, gt=0)
    reinforcement: float = Field(default=0.01, ge=0, le=0.1)


class AssociationAuditRequest(BaseModel):
    namespace: str = "default"
    limit: int = Field(default=2000, ge=1, le=10000)
    weak_strength: float = Field(default=0.15, ge=0, le=1)
    low_similarity: float = Field(default=0.08, ge=0, le=1)


class AssociationPruneRequest(BaseModel):
    namespace: str = "default"
    max_quality_score: float = Field(default=0.12, ge=0, le=1)
    dry_run: bool = True
    confirm: bool = False
    limit: int = Field(default=2000, ge=1, le=10000)


class RecordEvidenceRequest(BaseModel):
    namespace: str = "default"
    supports: bool = True
    source_reliability: float = Field(default=0.7, ge=0, le=1)
    weight: float = Field(default=1.0, gt=0, le=10)


class ConflictScanRequest(BaseModel):
    namespace: str = "default"
    max_memories: int = Field(default=200, ge=2, le=500)
    min_subject_overlap: float = Field(default=0.5, ge=0, le=1)


class ActivateRequest(BaseModel):
    query: str
    namespace: str = "default"
    limit: int = Field(default=10, ge=1, le=100)
    seed_limit: int = Field(default=5, ge=1, le=50)
    max_hops: int = Field(default=2, ge=0, le=5)
    decay: float = Field(default=0.65, ge=0, le=1)
    threshold: float = Field(default=0.05, ge=0)


@app.get("/health")
def health():
    return {"status": "ok", "service": "neuromem", "version": "0.6.0"}


@app.get("/v1/memory-types")
def memory_types():
    return {"types": sorted(MEMORY_TYPES)}


@app.post("/v1/memories")
def remember(request: RememberRequest):
    try:
        return memory.remember(**request.model_dump()).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/v1/recall")
def recall(request: RecallRequest):
    try:
        return [item.to_dict() for item in memory.recall(**request.model_dump())]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/v1/memories")
def list_memories(namespace: str = "default", limit: int = 100, memory_type: str | None = None):
    try:
        return [item.to_dict() for item in memory.list_memories(namespace=namespace, limit=limit, memory_type=memory_type)]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/v1/memories/{memory_id}")
def get_memory(memory_id: str, namespace: str = "default"):
    item = memory.get(memory_id, namespace=namespace)
    if item is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return item.to_dict()


@app.delete("/v1/memories/{memory_id}")
def forget(memory_id: str, namespace: str = "default"):
    if not memory.forget(memory_id, namespace=namespace):
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"deleted": True, "id": memory_id}



@app.get("/graph", response_class=HTMLResponse)
def graph_ui():
    """Serve the dependency-free interactive graph explorer."""
    page = Path(__file__).with_name("graph.html")
    return HTMLResponse(page.read_text(encoding="utf-8"))


@app.post("/v1/memories/{memory_id}/evidence")
def record_evidence(memory_id: str, request: RecordEvidenceRequest):
    result = memory.record_evidence(memory_id, **request.model_dump(exclude={"namespace"}),
                                    namespace=request.namespace)
    if result is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return result

@app.post("/v1/associations")
def associate(request: AssociateRequest):
    if not memory.associate(**request.model_dump()):
        raise HTTPException(status_code=404, detail="One or both memories were not found")
    return {"associated": True}


@app.get("/v1/memories/{memory_id}/related")
def related(memory_id: str, namespace: str = "default"):
    if memory.get(memory_id, namespace=namespace) is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return memory.related(memory_id, namespace=namespace)


@app.post("/v1/activate")
def activate(request: ActivateRequest):
    return [item.to_dict() for item in memory.activate(**request.model_dump())]


@app.get("/v1/graph")
def graph(namespace: str = "default", limit: int = 500):
    return memory.graph(namespace=namespace, limit=limit)


@app.post("/v1/associations/discover")
def discover_associations(request: AssociationDiscoveryRequest):
    return memory.discover_associations(**request.model_dump())


@app.post("/v1/associations/decay")
def decay_associations(request: AssociationDecayRequest):
    return memory.decay_associations(**request.model_dump())


@app.post("/v1/replay")
def replay(request: GraphMaintenanceRequest):
    return memory.replay(**request.model_dump())


@app.post("/v1/sleep-cycle")
def sleep_cycle(request: SleepCycleRequest):
    return memory.sleep_cycle(**request.model_dump())


@app.post("/v1/associations/audit")
def audit_associations(request: AssociationAuditRequest):
    return memory.audit_associations(**request.model_dump())


@app.post("/v1/associations/prune")
def prune_associations(request: AssociationPruneRequest):
    return memory.prune_associations(**request.model_dump())


@app.post("/v1/conflicts/scan")
def find_conflicts(request: ConflictScanRequest):
    return memory.find_conflicts(**request.model_dump())


@app.post("/v1/consolidate")
def consolidate(namespace: str = "default", max_items: int = 500):
    return memory.consolidate(namespace=namespace, max_items=max_items)


def run():
    import uvicorn
    uvicorn.run("neuromem.api:app", host=os.getenv("NEUROMEM_HOST", "127.0.0.1"),
                port=int(os.getenv("NEUROMEM_PORT", "8000")), reload=False)
