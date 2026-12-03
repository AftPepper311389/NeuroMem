"""SQLite persistence layer with additive schema migrations."""
import json
import sqlite3
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    namespace TEXT NOT NULL,
    importance REAL NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    source TEXT,
    tags TEXT NOT NULL DEFAULT '[]',
    metadata TEXT NOT NULL DEFAULT '{}',
    memory_type TEXT NOT NULL DEFAULT 'episodic',
    embedding TEXT,
    confidence REAL NOT NULL DEFAULT 0.5,
    source_reliability REAL NOT NULL DEFAULT 0.5,
    confirmation_count INTEGER NOT NULL DEFAULT 0,
    normalized_content TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_namespace ON memories(namespace);
CREATE TABLE IF NOT EXISTS associations (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 0.5,
    created_at TEXT NOT NULL,
    relation_type TEXT NOT NULL DEFAULT 'related',
    activation_count INTEGER NOT NULL DEFAULT 0,
    last_activated_at TEXT,
    last_decay_at TEXT,
    PRIMARY KEY (source_id, target_id),
    FOREIGN KEY(source_id) REFERENCES memories(id) ON DELETE CASCADE,
    FOREIGN KEY(target_id) REFERENCES memories(id) ON DELETE CASCADE
);
"""


class SQLiteStore:
    def __init__(self, path: str = "neuromem.db"):
        self.path = path
        if path != ":memory:":
            Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _initialize(self) -> None:
        with self.connect() as db:
            db.executescript(SCHEMA)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(memories)")}
            if "memory_type" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN memory_type TEXT NOT NULL DEFAULT 'episodic'")
            if "embedding" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN embedding TEXT")
            if "confidence" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN confidence REAL NOT NULL DEFAULT 0.5")
            if "source_reliability" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN source_reliability REAL NOT NULL DEFAULT 0.5")
            if "confirmation_count" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN confirmation_count INTEGER NOT NULL DEFAULT 0")
            if "normalized_content" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN normalized_content TEXT")
            db.execute("UPDATE memories SET normalized_content=lower(trim(content)) WHERE normalized_content IS NULL")
            db.execute("CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(namespace, memory_type)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_memories_namespace_updated ON memories(namespace, updated_at DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_memories_normalized ON memories(namespace, normalized_content)")
            # Upgrade existing association tables without dropping their edges.
            edge_columns = {row["name"] for row in db.execute("PRAGMA table_info(associations)")}
            migrations = {
                "relation_type": "ALTER TABLE associations ADD COLUMN relation_type TEXT NOT NULL DEFAULT 'related'",
                "activation_count": "ALTER TABLE associations ADD COLUMN activation_count INTEGER NOT NULL DEFAULT 0",
                "last_activated_at": "ALTER TABLE associations ADD COLUMN last_activated_at TEXT",
                "last_decay_at": "ALTER TABLE associations ADD COLUMN last_decay_at TEXT",
            }
            for name, statement in migrations.items():
                if name not in edge_columns:
                    db.execute(statement)
            db.execute("CREATE INDEX IF NOT EXISTS idx_associations_source ON associations(source_id)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_associations_target ON associations(target_id)")

    def save(self, memory: Any) -> None:
        data = memory.to_dict(include_embedding=True)
        with self.connect() as db:
            db.execute(
                """INSERT INTO memories
                (id, content, namespace, importance, created_at, updated_at, source, tags, metadata, memory_type, embedding, confidence, source_reliability, confirmation_count, normalized_content)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET content=excluded.content,
                namespace=excluded.namespace, importance=excluded.importance,
                updated_at=excluded.updated_at, source=excluded.source,
                tags=excluded.tags, metadata=excluded.metadata,
                memory_type=excluded.memory_type, embedding=excluded.embedding,
                confidence=excluded.confidence, source_reliability=excluded.source_reliability,
                confirmation_count=excluded.confirmation_count,
                normalized_content=excluded.normalized_content""",
                (data["id"], data["content"], data["namespace"], data["importance"],
                 data["created_at"], data["updated_at"], data["source"],
                 json.dumps(data["tags"]), json.dumps(data["metadata"]),
                 data["memory_type"], json.dumps(data["embedding"]) if data["embedding"] is not None else None,
                 data["confidence"], data["source_reliability"], data["confirmation_count"],
                 " ".join(data["content"].split()).casefold()),
            )

    def get(self, memory_id: str):
        with self.connect() as db:
            return db.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()

    def list(self, namespace: str, limit: int = 100, memory_type: str | None = None):
        with self.connect() as db:
            if memory_type:
                return db.execute(
                    "SELECT * FROM memories WHERE namespace=? AND memory_type=? ORDER BY updated_at DESC LIMIT ?",
                    (namespace, memory_type, limit),
                ).fetchall()
            return db.execute(
                "SELECT * FROM memories WHERE namespace=? ORDER BY updated_at DESC LIMIT ?",
                (namespace, limit),
            ).fetchall()


    def find_duplicate(self, namespace: str, normalized_content: str):
        with self.connect() as db:
            return db.execute(
                "SELECT * FROM memories WHERE namespace=? AND normalized_content=? LIMIT 1",
                (namespace, normalized_content),
            ).fetchone()

    def search_candidates(self, namespace: str, terms: list[str], limit: int = 2000,
                          memory_type: str | None = None):
        """Fetch lexical matches plus a small recent candidate window for semantic ranking."""
        limit = max(1, min(int(limit), 5000))
        clauses = []
        params: list[Any] = [namespace]
        if memory_type:
            clauses.append("memory_type=?")
            params.append(memory_type)
        match = []
        for term in terms[:20]:
            match.append("(content LIKE ? OR tags LIKE ?)")
            params.extend([f"%{term}%", f"%{term}%"])
        lexical_clause = "(" + " OR ".join(match) + ")" if match else "0"
        type_clause = " AND ".join(clauses) if clauses else "1=1"
        sql = (
            f"SELECT * FROM memories WHERE namespace=? AND {type_clause} "
            f"AND ({lexical_clause} OR id IN (SELECT id FROM memories "
            f"WHERE namespace=? {'AND memory_type=?' if memory_type else ''} "
            "ORDER BY updated_at DESC LIMIT 300)) "
            "ORDER BY updated_at DESC LIMIT ?"
        )
        params.append(namespace)
        if memory_type:
            params.append(memory_type)
        params.append(limit)
        with self.connect() as db:
            return db.execute(sql, tuple(params)).fetchall()

    def related_memories(self, memory_id: str, namespace: str):
        with self.connect() as db:
            return db.execute(
                """SELECT a.*, m.id AS id, m.content, m.namespace, m.importance,
                m.created_at, m.updated_at, m.source, m.tags, m.metadata, m.memory_type,
                m.embedding, m.confidence, m.source_reliability, m.confirmation_count
                FROM associations a
                JOIN memories m ON m.id=CASE WHEN a.source_id=? THEN a.target_id ELSE a.source_id END
                WHERE (a.source_id=? OR a.target_id=?) AND m.namespace=?
                ORDER BY a.strength DESC""",
                (memory_id, memory_id, memory_id, namespace),
            ).fetchall()

    def update_confidence(self, memory_id: str, namespace: str, confidence: float,
                          source_reliability: float, confirmation_count: int) -> bool:
        with self.connect() as db:
            cur = db.execute(
                """UPDATE memories SET confidence=?, source_reliability=?,
                confirmation_count=?, updated_at=strftime('%Y-%m-%dT%H:%M:%f+00:00','now')
                WHERE id=? AND namespace=?""",
                (min(1.0, max(0.0, confidence)), min(1.0, max(0.0, source_reliability)),
                 max(0, int(confirmation_count)), memory_id, namespace),
            )
            return cur.rowcount > 0

    def delete(self, memory_id: str, namespace: str) -> bool:
        with self.connect() as db:
            cur = db.execute("DELETE FROM memories WHERE id=? AND namespace=?", (memory_id, namespace))
            return cur.rowcount > 0

    def add_association(self, source_id: str, target_id: str, strength: float,
                        created_at: str, relation_type: str = "related"):
        with self.connect() as db:
            db.execute(
                """INSERT INTO associations(source_id,target_id,strength,created_at,relation_type)
                VALUES(?,?,?,?,?)
                ON CONFLICT(source_id,target_id) DO UPDATE SET
                strength=excluded.strength, relation_type=excluded.relation_type""",
                (source_id, target_id, strength, created_at, relation_type),
            )

    def associations(self, memory_id: str):
        with self.connect() as db:
            return db.execute(
                "SELECT * FROM associations WHERE source_id=? OR target_id=?",
                (memory_id, memory_id),
            ).fetchall()

    def activate_association(self, source_id: str, target_id: str, activated_at: str):
        with self.connect() as db:
            db.execute(
                """UPDATE associations SET activation_count=activation_count+1,
                last_activated_at=? WHERE source_id=? AND target_id=?""",
                (activated_at, source_id, target_id),
            )


    def association_between(self, left_id: str, right_id: str):
        with self.connect() as db:
            return db.execute(
                """SELECT * FROM associations
                WHERE (source_id=? AND target_id=?) OR (source_id=? AND target_id=?)
                ORDER BY created_at LIMIT 1""",
                (left_id, right_id, right_id, left_id),
            ).fetchone()

    def set_association_strength(self, source_id: str, target_id: str, strength: float):
        with self.connect() as db:
            db.execute(
                "UPDATE associations SET strength=? WHERE source_id=? AND target_id=?",
                (min(1.0, max(0.0, strength)), source_id, target_id),
            )

    def reinforce_association(self, left_id: str, right_id: str, amount: float,
                              activated_at: str) -> bool:
        edge = self.association_between(left_id, right_id)
        if edge is None:
            return False
        new_strength = min(1.0, float(edge["strength"]) + max(0.0, amount))
        with self.connect() as db:
            db.execute(
                """UPDATE associations SET strength=?, activation_count=activation_count+1,
                last_activated_at=? WHERE source_id=? AND target_id=?""",
                (new_strength, activated_at, edge["source_id"], edge["target_id"]),
            )
        return True


    def decay_association(self, source_id: str, target_id: str, strength: float,
                          decayed_at: str):
        with self.connect() as db:
            db.execute(
                """UPDATE associations SET strength=?, last_decay_at=?
                WHERE source_id=? AND target_id=?""",
                (min(1.0, max(0.0, strength)), decayed_at, source_id, target_id),
            )


    def list_associations(self, namespace: str, limit: int = 2000):
        with self.connect() as db:
            return db.execute(
                """SELECT a.* FROM associations a
                JOIN memories s ON s.id=a.source_id
                JOIN memories t ON t.id=a.target_id
                WHERE s.namespace=? AND t.namespace=?
                ORDER BY a.strength ASC, a.created_at ASC LIMIT ?""",
                (namespace, namespace, max(1, min(int(limit), 10000))),
            ).fetchall()

    def delete_association(self, source_id: str, target_id: str) -> bool:
        with self.connect() as db:
            cur = db.execute(
                "DELETE FROM associations WHERE source_id=? AND target_id=?",
                (source_id, target_id),
            )
            if cur.rowcount:
                return True
            cur = db.execute(
                "DELETE FROM associations WHERE source_id=? AND target_id=?",
                (target_id, source_id),
            )
            return cur.rowcount > 0


    def association_edges(self, namespace: str, limit: int = 10000):
        with self.connect() as db:
            return db.execute(
                """SELECT a.* FROM associations a
                JOIN memories s ON s.id=a.source_id
                JOIN memories t ON t.id=a.target_id
                WHERE s.namespace=? AND t.namespace=?
                ORDER BY a.strength DESC LIMIT ?""",
                (namespace, namespace, max(1, min(int(limit), 20000))),
            ).fetchall()

    def graph(self, namespace: str, limit: int = 500):
        with self.connect() as db:
            nodes = db.execute(
                "SELECT id, content, memory_type, importance, confidence FROM memories WHERE namespace=? ORDER BY updated_at DESC LIMIT ?",
                (namespace, limit),
            ).fetchall()
            edges = db.execute(
                """WITH selected AS (
                    SELECT id FROM memories WHERE namespace=?
                    ORDER BY updated_at DESC LIMIT ?
                )
                SELECT a.* FROM associations a
                JOIN selected s ON s.id=a.source_id
                JOIN selected t ON t.id=a.target_id
                ORDER BY a.strength DESC LIMIT ?""",
                (namespace, limit, limit * 4),
            ).fetchall()
            return nodes, edges
