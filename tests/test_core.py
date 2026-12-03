import pytest
from neuromem import NeuroMem


def test_remember_and_get(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    item = engine.remember("The project is called NeuroMem", importance=0.8)
    loaded = engine.get(item.id)
    assert loaded is not None and loaded.content == item.content


def test_recall_ranks_matching_content(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    engine.remember("The user prefers Python programming", importance=0.7)
    engine.remember("The sky is blue", importance=0.5)
    results = engine.recall("Python programming")
    assert results and "Python" in results[0].content


def test_namespaces_are_isolated(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    item = engine.remember("Private note", namespace="alice")
    assert engine.get(item.id, namespace="bob") is None
    assert engine.forget(item.id, namespace="bob") is False
    assert engine.get(item.id, namespace="alice") is not None


def test_association_and_forget(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    a, b = engine.remember("First memory"), engine.remember("Second memory")
    assert engine.associate(a.id, b.id)
    assert len(engine.related(a.id)) == 1
    assert engine.forget(b.id) and engine.related(a.id) == []


def test_duplicate_reinforcement(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    first = engine.remember("Repeated experience", importance=0.4, tags=["a"])
    second = engine.remember(" repeated   experience ", importance=0.4, tags=["b"])
    assert first.id == second.id and set(second.tags) == {"a", "b"}


def test_empty_content_rejected(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    with pytest.raises(ValueError):
        engine.remember("   ")


def test_memory_layers_and_filtering(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    engine.remember("Python is used here", memory_type="semantic")
    engine.remember("I ran a script", memory_type="episodic")
    assert len(engine.list_memories(memory_type="semantic")) == 1
    assert len(engine.recall("Python", memory_type="semantic")) == 1


def test_consolidation_promotes_important_episodes(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    item = engine.remember("Important stable fact", importance=0.95)
    assert engine.consolidate()["promoted"] == 1
    assert engine.get(item.id).memory_type == "semantic"


def test_optional_embedding_similarity(tmp_path):
    class TinyProvider:
        def embed(self, text):
            return [1.0, 0.0] if "cat" in text.lower() or "feline" in text.lower() else [0.0, 1.0]
    engine = NeuroMem(str(tmp_path / "memory.db"), embedding_provider=TinyProvider())
    cat = engine.remember("A cat is sleeping")
    engine.remember("The weather is rainy")
    assert engine.recall("feline")[0].memory.id == cat.id


def test_migrates_legacy_database(tmp_path):
    import sqlite3
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as db:
        db.execute("""
            CREATE TABLE memories (
                id TEXT PRIMARY KEY, content TEXT NOT NULL, namespace TEXT NOT NULL,
                importance REAL NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                source TEXT, tags TEXT NOT NULL DEFAULT '[]', metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        db.execute(
            "INSERT INTO memories (id, content, namespace, importance, created_at, updated_at) "
            "VALUES ('legacy-1', 'Old memory', 'default', 0.6, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
        )
    engine = NeuroMem(str(path))
    migrated = engine.get("legacy-1")
    assert migrated is not None
    assert migrated.content == "Old memory"
    assert migrated.memory_type == "episodic"
