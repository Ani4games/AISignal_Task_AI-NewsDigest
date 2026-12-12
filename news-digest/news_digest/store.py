"""Edition storage in SQLite (standard library, no server to set up)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Optional


class EditionStore:
    def __init__(self, path: str = "data/editions.db"):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._run(
            "CREATE TABLE IF NOT EXISTS editions ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, payload TEXT, markdown TEXT)"
        )

    def _run(self, sql: str, params: tuple = ()):
        # A new connection per call is safe across FastAPI's worker threads.
        # closing() releases the file (matters on Windows); "with conn" commits.
        with closing(sqlite3.connect(self.path)) as conn, conn:
            cursor = conn.execute(sql, params)
            return cursor.fetchone(), cursor.lastrowid

    def save(self, edition: dict, markdown: str) -> int:
        _, row_id = self._run(
            "INSERT INTO editions (created_at, payload, markdown) VALUES (?, ?, ?)",
            (edition["generated_at"], json.dumps(edition, ensure_ascii=False), markdown),
        )
        return row_id

    def latest(self) -> Optional[tuple[int, dict, str]]:
        row, _ = self._run("SELECT id, payload, markdown FROM editions ORDER BY id DESC LIMIT 1")
        return (row[0], json.loads(row[1]), row[2]) if row else None
