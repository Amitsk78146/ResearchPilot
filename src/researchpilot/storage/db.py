import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from researchpilot import config


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResearchPilotDB:
    """Lightweight SQLite persistence for chat threads, messages, and paper metadata."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path or config.DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    route TEXT,
                    sources_json TEXT,
                    verification_json TEXT,
                    latency_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES threads(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS papers (
                    paper_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    num_pages INTEGER DEFAULT 0,
                    num_chunks INTEGER DEFAULT 0,
                    ingested_at TEXT NOT NULL
                );
                """
            )

    def create_thread(self, title: str = "New Research Chat", thread_id: str | None = None) -> dict:
        tid = thread_id or str(uuid.uuid4())
        now = _utc_now()
        clean_title = (title or "New Research Chat").strip()[:120]
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO threads (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (tid, clean_title, now, now),
            )
        return self.get_thread(tid) or {
            "id": tid,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
        }

    def list_threads(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.id, t.title, t.created_at, t.updated_at, COUNT(m.id) AS message_count
                FROM threads t
                LEFT JOIN messages m ON m.thread_id = t.id
                GROUP BY t.id
                ORDER BY t.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM threads WHERE id = ?",
                (thread_id,),
            ).fetchone()
        return dict(row) if row else None

    def delete_thread(self, thread_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
        return cur.rowcount > 0

    def add_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        route: str | None = None,
        sources: list[dict] | None = None,
        verification: dict | None = None,
        latency_ms: dict | None = None,
    ) -> dict:
        now = _utc_now()
        if not self.get_thread(thread_id):
            auto_title = content.strip()[:60] if role == "user" else "New Research Chat"
            self.create_thread(title=auto_title, thread_id=thread_id)

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (
                    thread_id, role, content, route,
                    sources_json, verification_json, latency_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    role,
                    content,
                    route,
                    json.dumps(sources) if sources is not None else None,
                    json.dumps(verification) if verification is not None else None,
                    json.dumps(latency_ms) if latency_ms is not None else None,
                    now,
                ),
            )
            msg_id = cur.lastrowid

            # Auto-title thread from first user prompt if still default
            if role == "user":
                conn.execute(
                    """
                    UPDATE threads
                    SET title = CASE WHEN title = 'New Research Chat' THEN ? ELSE title END,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (content.strip()[:60], now, thread_id),
                )
            else:
                conn.execute("UPDATE threads SET updated_at = ? WHERE id = ?", (now, thread_id))

        return {
            "id": msg_id,
            "thread_id": thread_id,
            "role": role,
            "content": content,
            "route": route,
            "sources": sources or [],
            "verification": verification,
            "latency_ms": latency_ms,
            "created_at": now,
        }

    def get_messages(self, thread_id: str, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, thread_id, role, content, route,
                       sources_json, verification_json, latency_json, created_at
                FROM messages
                WHERE thread_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (thread_id, limit),
            ).fetchall()

        messages: list[dict] = []
        for r in rows:
            item = dict(r)
            item["sources"] = json.loads(item.pop("sources_json") or "[]")
            ver_raw = item.pop("verification_json")
            item["verification"] = json.loads(ver_raw) if ver_raw else None
            lat_raw = item.pop("latency_json")
            item["latency_ms"] = json.loads(lat_raw) if lat_raw else None
            messages.append(item)
        return messages

    def get_recent_history(self, thread_id: str, max_turns: int = 6) -> list[dict[str, str]]:
        """Return recent (role, content) turns formatted for LLM context & query rewriting."""
        msgs = self.get_messages(thread_id, limit=max_turns * 2)
        return [
            {"role": m["role"], "content": m["content"]}
            for m in msgs[-(max_turns * 2) :]
            if m["role"] in {"user", "assistant"}
        ]

    def upsert_paper(
        self,
        paper_id: str,
        filename: str,
        num_pages: int = 0,
        num_chunks: int = 0,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO papers (paper_id, filename, num_pages, num_chunks, ingested_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(paper_id) DO UPDATE SET
                    filename = excluded.filename,
                    num_pages = excluded.num_pages,
                    num_chunks = excluded.num_chunks,
                    ingested_at = excluded.ingested_at
                """,
                (paper_id, filename, num_pages, num_chunks, now),
            )

    def list_papers(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT paper_id, filename, num_pages, num_chunks, ingested_at FROM papers ORDER BY ingested_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_paper(self, filename: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM papers WHERE filename = ?", (filename,))
        return cur.rowcount > 0