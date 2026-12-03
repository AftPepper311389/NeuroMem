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


def test_discover_associations_uses_similarity_and_namespace_scope(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    a = engine.remember("Python SQLite database storage", namespace="alpha")
    b = engine.remember("SQLite database persistence with Python", namespace="alpha")
    hidden = engine.remember("Python SQLite database", namespace="beta")
    result = engine.discover_associations(namespace="alpha", min_similarity=0.3)
    assert result["created"] == 1
    assert engine.related(a.id, namespace="alpha")[0]["memory"]["id"] == b.id
    assert engine.related(hidden.id, namespace="beta") == []


def test_coactivation_reinforces_existing_association(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    seed = engine.remember("Python project architecture", importance=0.9)
    neighbor = engine.remember("Python project database design", importance=0.2)
    engine.associate(seed.id, neighbor.id, strength=0.4)
    engine.activate("Python project", seed_limit=2, max_hops=1, decay=0.9, hebbian_rate=0.05)
    edge = engine.store.association_between(seed.id, neighbor.id)
    assert edge["strength"] > 0.4
    assert edge["activation_count"] >= 1


def test_association_decay_is_incremental_not_compounded(tmp_path):
    from datetime import datetime, timedelta, timezone
    import sqlite3
    path = tmp_path / "memory.db"
    engine = NeuroMem(str(path))
    a = engine.remember("Memory A")
    b = engine.remember("Memory B")
    engine.associate(a.id, b.id, strength=0.8)
    old = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    with sqlite3.connect(path) as db:
        db.execute("UPDATE associations SET last_activated_at=NULL, last_decay_at=? WHERE source_id=? AND target_id=?",
                   (old, a.id, b.id))
    engine.decay_associations(half_life_days=1)
    first = engine.store.association_between(a.id, b.id)["strength"]
    assert first == pytest.approx(0.4, rel=0.03)
    engine.decay_associations(half_life_days=1)
    second = engine.store.association_between(a.id, b.id)["strength"]
    assert second == pytest.approx(first, rel=0.03)


def test_replay_reinforces_only_edges_inside_selected_set(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    a = engine.remember("Important memory A", importance=0.95)
    b = engine.remember("Important memory B", importance=0.9)
    c = engine.remember("Low priority memory C", importance=0.1)
    engine.associate(a.id, b.id, strength=0.5)
    engine.associate(a.id, c.id, strength=0.5)
    result = engine.replay(max_memories=2, reinforcement=0.05)
    assert result["edges_strengthened"] == 1
    assert engine.store.association_between(a.id, b.id)["strength"] == pytest.approx(0.55)
    assert engine.store.association_between(a.id, c.id)["strength"] == pytest.approx(0.5)


def test_sleep_cycle_returns_separate_maintenance_results(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    engine.remember("Important episode", importance=0.95)
    result = engine.sleep_cycle()
    assert set(result) == {"replay", "decay", "consolidation"}
    assert result["consolidation"]["promoted"] == 1


def test_association_audit_flags_weak_edges_without_mutating(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    a = engine.remember("The server runs PostgreSQL", namespace="team")
    b = engine.remember("A bicycle is parked outside", namespace="team")
    engine.associate(a.id, b.id, namespace="team", strength=0.05)
    report = engine.audit_associations(namespace="team")
    assert report["examined"] == 1
    assert report["flagged"] == 1
    assert "weak_strength" in report["findings"][0]["reasons"]
    assert engine.store.association_between(a.id, b.id) is not None


def test_association_pruning_requires_explicit_confirmation(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    a = engine.remember("Memory about astronomy")
    b = engine.remember("Memory about cooking")
    engine.associate(a.id, b.id, strength=0.01)
    preview = engine.prune_associations(max_quality_score=0.2)
    assert preview["candidates"] == 1 and preview["removed"] == 0
    assert engine.store.association_between(a.id, b.id) is not None
    blocked = engine.prune_associations(max_quality_score=0.2, dry_run=False, confirm=False)
    assert blocked["removed"] == 0
    removed = engine.prune_associations(max_quality_score=0.2, dry_run=False, confirm=True)
    assert removed["removed"] == 1
    assert engine.store.association_between(a.id, b.id) is None


def test_association_audit_and_pruning_are_namespace_scoped(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    a = engine.remember("Alpha memory one", namespace="alpha")
    b = engine.remember("Beta memory two", namespace="beta")
    assert engine.associate(a.id, b.id, namespace="alpha") is False
    assert engine.audit_associations(namespace="alpha")["examined"] == 0
    assert engine.prune_associations(namespace="alpha", dry_run=False, confirm=True)["removed"] == 0


def test_conflict_scan_reports_opposing_polarity_candidates(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    engine.remember("The production server is enabled", namespace="ops")
    engine.remember("The production server is not enabled", namespace="ops")
    engine.remember("The office coffee machine is broken", namespace="ops")
    result = engine.find_conflicts(namespace="ops", min_subject_overlap=0.5)
    assert result["candidate_conflicts"] == 1
    candidate = result["candidates"][0]
    assert candidate["requires_review"] is True
    assert candidate["reason"] == "opposing_polarity_with_shared_terms"


def test_conflict_scan_does_not_cross_namespaces(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    engine.remember("The server is enabled", namespace="alpha")
    engine.remember("The server is not enabled", namespace="beta")
    assert engine.find_conflicts(namespace="alpha")["candidate_conflicts"] == 0


def test_graph_snapshot_includes_visualization_metadata(tmp_path):
    engine = NeuroMem(str(tmp_path / "memory.db"))
    a = engine.remember("Graph node A")
    b = engine.remember("Graph node B")
    isolated = engine.remember("Isolated graph node")
    engine.associate(a.id, b.id, strength=0.8)
    graph = engine.graph()
    assert graph["stats"] == {"node_count": 3, "edge_count": 1, "isolated_node_count": 1}
    degrees = {node["id"]: node["degree"] for node in graph["nodes"]}
    assert degrees[a.id] == degrees[b.id] == 1
    assert degrees[isolated.id] == 0
    assert graph["edges"][0]["id"] == f"{a.id}:{b.id}"


def test_confidence_evidence_updates_and_persists(tmp_path):
    path = str(tmp_path / "trust.db")
    engine = NeuroMem(path)
    item = engine.remember("The service uses PostgreSQL", confidence=0.4,
                           source_reliability=0.6)
    updated = engine.record_evidence(item.id, supports=True, source_reliability=1.0)
    assert updated["confidence"] > 0.4
    assert updated["confirmation_count"] == 1
    reopened = NeuroMem(path).get(item.id)
    assert reopened.confidence == pytest.approx(updated["confidence"])
    assert reopened.source_reliability > 0.6


def test_challenging_evidence_reduces_confidence(tmp_path):
    engine = NeuroMem(str(tmp_path / "trust.db"))
    item = engine.remember("The feature is enabled", confidence=0.9,
                           source_reliability=0.9)
    updated = engine.record_evidence(item.id, supports=False, source_reliability=1.0)
    assert updated["confidence"] < 0.9


def test_duplicate_lookup_normalizes_whitespace_and_merges_provenance(tmp_path):
    engine = NeuroMem(str(tmp_path / "dedupe.db"))
    first = engine.remember("Project uses   SQLite", confidence=0.4)
    second = engine.remember("  PROJECT uses SQLite ", confidence=0.9,
                             source_reliability=0.95)
    assert first.id == second.id
    assert second.confidence == pytest.approx(0.9)
    assert second.source_reliability == pytest.approx(0.95)
    assert len(engine.list_memories()) == 1


def test_semantic_recall_keeps_recent_candidates_for_embedding_provider(tmp_path):
    class TinyProvider:
        def embed(self, text):
            return [1.0, 0.0] if "cat" in text.lower() or "feline" in text.lower() else [0.0, 1.0]
    engine = NeuroMem(str(tmp_path / "semantic.db"), embedding_provider=TinyProvider())
    cat = engine.remember("A cat is sleeping")
    engine.remember("The weather is rainy")
    assert engine.recall("feline")[0].memory.id == cat.id


def test_conflict_scan_detects_numeric_mismatch_and_respects_context(tmp_path):
    engine = NeuroMem(str(tmp_path / "facts.db"))
    engine.remember("The cache limit is 128 MB", namespace="ops",
                    metadata={"environment": "production"})
    engine.remember("The cache limit is 256 MB", namespace="ops",
                    metadata={"environment": "production"})
    engine.remember("The cache limit is 512 MB", namespace="ops",
                    metadata={"environment": "staging"})
    result = engine.find_conflicts(namespace="ops")
    assert result["candidate_conflicts"] == 1
    assert result["candidates"][0]["conflict_type"] == "numeric_value_mismatch"
    assert result["skipped_context_mismatch"] >= 1


def test_conflict_scan_respects_non_overlapping_validity_periods(tmp_path):
    engine = NeuroMem(str(tmp_path / "facts.db"))
    engine.remember("The service is enabled", namespace="ops",
                    metadata={"valid_from": "2024-01-01", "valid_to": "2024-12-31"})
    engine.remember("The service is not enabled", namespace="ops",
                    metadata={"valid_from": "2025-01-01", "valid_to": "2025-12-31"})
    result = engine.find_conflicts(namespace="ops")
    assert result["candidate_conflicts"] == 0
    assert result["skipped_non_overlapping_time"] == 1


def test_chinese_conflict_scan_supports_character_ngrams(tmp_path):
    engine = NeuroMem(str(tmp_path / "facts.db"))
    engine.remember("生产服务器已经启用", namespace="cn")
    engine.remember("生产服务器没有启用", namespace="cn")
    assert engine.find_conflicts(namespace="cn", min_subject_overlap=0.4)["candidate_conflicts"] == 1


def test_related_memories_uses_single_join_and_includes_confidence(tmp_path):
    engine = NeuroMem(str(tmp_path / "related.db"))
    a = engine.remember("First linked memory")
    b = engine.remember("Second linked memory", confidence=0.85)
    engine.associate(a.id, b.id)
    related = engine.related(a.id)
    assert related[0]["memory"]["id"] == b.id
    assert related[0]["memory"]["confidence"] == pytest.approx(0.85)


def test_graph_nodes_include_confidence_for_ui(tmp_path):
    engine = NeuroMem(str(tmp_path / "graph.db"))
    item = engine.remember("Trust annotated node", confidence=0.92)
    node = engine.graph()["nodes"][0]
    assert node["id"] == item.id
    assert node["confidence"] == pytest.approx(0.92)
