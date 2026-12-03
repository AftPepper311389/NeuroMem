"""Optional FastAPI interface."""
import os

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install NeuroMem with: pip install 'neuromem[api]'") from exc

from .core import NeuroMem

app = FastAPI(title="NeuroMem API", version="0.1.0",
              description="Model-agnostic biologically inspired AI memory service.")
memory = NeuroMem()


class RememberRequest(BaseModel):
    content: str = Field(min_length=1)
    namespace: str = "default"
    importance: float = Field(default=0.5, ge=0, le=1)
    source: str | None = None
    tags: list[str] = []
    metadata: dict = {}


class RecallRequest(BaseModel):
    query: str
    namespace: str = "default"
    limit: int = Field(default=10, ge=1, le=100)
    min_score: float = Field(default=0, ge=0)


class AssociateRequest(BaseModel):
    source_id: str
    target_id: str
    namespace: str = "default"
    strength: float = Field(default=0.5, ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok", "service": "neuromem"}


@app.post("/v1/memories")
def remember(request: RememberRequest):
    try:
        item = memory.remember(**request.model_dump())
        return item.to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/v1/recall")
def recall(request: RecallRequest):
    return [item.to_dict() for item in memory.recall(**request.model_dump())]


@app.get("/v1/memories")
def list_memories(namespace: str = "default", limit: int = 100):
    return [item.to_dict() for item in memory.list_memories(namespace=namespace, limit=limit)]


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


def run():
    import uvicorn
    uvicorn.run("neuromem.api:app", host=os.getenv("NEUROMEM_HOST", "127.0.0.1"),
                port=int(os.getenv("NEUROMEM_PORT", "8000")), reload=False)
