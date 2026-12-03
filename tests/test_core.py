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


def test_spreading_activation_retrieves_associated_memory(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    seed = engine.remember("Python project architecture", importance=0.9)
    neighbor = engine.remember("The database engine is PostgreSQL", importance=0.1)
    assert engine.associate(seed.id, neighbor.id, strength=0.9, relation_type="uses")
    results = engine.activate("Python project", seed_limit=1, max_hops=2, decay=0.8)
    ids = [item.memory.id for item in results]
    assert seed.id in ids and neighbor.id in ids
    assert engine.related(seed.id)[0]["relation_type"] == "uses"
    assert engine.related(seed.id)[0]["activation_count"] >= 1


def test_spreading_activation_is_namespace_isolated(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    seed = engine.remember("Python workspace", namespace="alpha", importance=0.9)
    hidden = engine.remember("Secret unrelated fact", namespace="beta", importance=0.9)
    assert engine.associate(seed.id, hidden.id, namespace="alpha") is False
    graph = engine.graph(namespace="alpha")
    assert {node["id"] for node in graph["nodes"]} == {seed.id}
    assert all(hidden.id not in (edge["source"], edge["target"]) for edge in graph["edges"])


def test_spreading_activation_handles_cycles_and_limits(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    a = engine.remember("Python task memory", importance=0.9)
    b = engine.remember("Compiler configuration", importance=0.2)
    c = engine.remember("Build system notes", importance=0.2)
    engine.associate(a.id, b.id, strength=0.9)
    engine.associate(b.id, c.id, strength=0.9)
    engine.associate(c.id, a.id, strength=0.9)
    results = engine.activate("Python task", seed_limit=1, max_hops=5, decay=0.8, limit=10)
    ids = [item.memory.id for item in results]
    assert len(ids) == len(set(ids))
    assert set(ids) == {a.id, b.id, c.id}
    assert len(engine.graph()["edges"]) == 3


def test_migrates_legacy_association_columns(tmp_path):
    import sqlite3
    path = tmp_path / "legacy_edges.db"
    with sqlite3.connect(path) as db:
        db.execute("""
            CREATE TABLE memories (
                id TEXT PRIMARY KEY, content TEXT NOT NULL, namespace TEXT NOT NULL,
                importance REAL NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                source TEXT, tags TEXT NOT NULL DEFAULT '[]', metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        db.execute("""
            CREATE TABLE associations (
                source_id TEXT NOT NULL, target_id TEXT NOT NULL,
                strength REAL NOT NULL DEFAULT 0.5, created_at TEXT NOT NULL,
                PRIMARY KEY (source_id, target_id)
            )
        """)
    engine = NeuroMem(str(path))
    assert "nodes" in engine.graph()


def test_activation_does_not_seed_unrelated_recent_memories(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    engine.remember("A recent unrelated shopping note", importance=1.0)
    engine.remember("Another unrelated reminder", importance=1.0)
    assert engine.activate("quantum processor architecture") == []
