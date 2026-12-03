import pytest
from fastapi.testclient import TestClient


def test_graph_page_and_evidence_api(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROMEM_DB", str(tmp_path / "api.db"))
    from neuromem.api import app

    client = TestClient(app)
    page = client.get("/graph")
    assert page.status_code == 200
    assert "NeuroMem Graph" in page.text

    created = client.post("/v1/memories", json={
        "content": "The API service uses SQLite",
        "namespace": "integration",
        "confidence": 0.9,
        "source_reliability": 0.9,
        "source": "verified integration test",
    })
    assert created.status_code == 200
    memory_id = created.json()["id"]

    evidence = client.post(f"/v1/memories/{memory_id}/evidence", json={
        "namespace": "integration",
        "supports": False,
        "source_reliability": 1.0,
    })
    assert evidence.status_code == 200
    assert evidence.json()["confidence"] < 0.9
    assert evidence.json()["confirmation_count"] == 1

    graph = client.get("/v1/graph", params={"namespace": "integration"})
    assert graph.status_code == 200
    assert graph.json()["nodes"][0]["confidence"] == pytest.approx(
        evidence.json()["confidence"]
    )
