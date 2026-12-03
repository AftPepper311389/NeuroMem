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
    embedding TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_namespace ON memories(namespace);
CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(namespace, memory_type);
CREATE TABLE IF NOT EXISTS associations (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 0.5,
    created_at TEXT NOT NULL,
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
            # Additive migrations keep databases created by NeuroMem 0.1 usable.
            if "memory_type" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN memory_type TEXT NOT NULL DEFAULT 'episodic'")
            if "embedding" not in columns:
                db.execute("ALTER TABLE memories ADD COLUMN embedding TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(namespace, memory_type)")

    def save(self, memory: Any) -> None:
        data = memory.to_dict(include_embedding=True)
        with self.connect() as db:
            db.execute(
                """INSERT INTO memories
                (id, content, namespace, importance, created_at, updated_at, source, tags, metadata, memory_type, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET content=excluded.content,
                namespace=excluded.namespace, importance=excluded.importance,
                updated_at=excluded.updated_at, source=excluded.source,
                tags=excluded.tags, metadata=excluded.metadata,
                memory_type=excluded.memory_type, embedding=excluded.embedding""",
                (data["id"], data["content"], data["namespace"], data["importance"],
                 data["created_at"], data["updated_at"], data["source"],
                 json.dumps(data["tags"]), json.dumps(data["metadata"]),
                 data["memory_type"], json.dumps(data["embedding"]) if data["embedding"] is not None else None),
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

    def delete(self, memory_id: str, namespace: str) -> bool:
        with self.connect() as db:
            cur = db.execute("DELETE FROM memories WHERE id=? AND namespace=?", (memory_id, namespace))
            return cur.rowcount > 0

    def add_association(self, source_id: str, target_id: str, strength: float, created_at: str):
        with self.connect() as db:
            db.execute(
                "INSERT INTO associations(source_id,target_id,strength,created_at) VALUES(?,?,?,?) "
                "ON CONFLICT(source_id,target_id) DO UPDATE SET strength=excluded.strength",
                (source_id, target_id, strength, created_at),
            )

    def associations(self, memory_id: str):
        with self.connect() as db:
            return db.execute(
                "SELECT * FROM associations WHERE source_id=? OR target_id=?",
                (memory_id, memory_id),
            ).fetchall()
