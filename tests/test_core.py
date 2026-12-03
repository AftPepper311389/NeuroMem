import pytest
from neuromem import NeuroMem


def test_remember_and_get(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    item = engine.remember("The project is called NeuroMem", importance=0.8)
    loaded = engine.get(item.id)
    assert loaded is not None
    assert loaded.content == item.content


def test_recall_ranks_matching_content(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    engine.remember("The user prefers Python programming", importance=0.7)
    engine.remember("The sky is blue", importance=0.5)
    results = engine.recall("Python programming")
    assert results
    assert "Python" in results[0].content


def test_namespaces_are_isolated(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    item = engine.remember("Private note", namespace="alice")
    assert engine.get(item.id, namespace="bob") is None
    assert engine.forget(item.id, namespace="bob") is False
    assert engine.get(item.id, namespace="alice") is not None


def test_association_and_forget(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    a = engine.remember("First memory")
    b = engine.remember("Second memory")
    assert engine.associate(a.id, b.id)
    assert len(engine.related(a.id)) == 1
    assert engine.forget(b.id)
    assert engine.related(a.id) == []


def test_duplicate_reinforcement(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    first = engine.remember("Repeated experience", importance=0.4, tags=["a"])
    second = engine.remember(" repeated   experience ", importance=0.4, tags=["b"])
    assert first.id == second.id
    assert set(second.tags) == {"a", "b"}


def test_empty_content_rejected(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    with pytest.raises(ValueError):
        engine.remember("   ")
