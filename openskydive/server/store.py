"""An audit record in SQLite: requests, replies and typed text in plain text, never pictures."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
import time
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from pydantic_core import to_jsonable_python

_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA secure_delete = ON;
CREATE TABLE IF NOT EXISTS session (
    id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    created_at REAL NOT NULL
) STRICT;
CREATE TABLE IF NOT EXISTS event (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES session (id) ON DELETE CASCADE,
    at REAL NOT NULL,
    kind TEXT NOT NULL,
    body TEXT NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS event_by_session ON event (session_id, id);
CREATE INDEX IF NOT EXISTS session_by_age ON session (created_at);
"""
_DAY = 86_400


class EventKind(StrEnum):
    REQUEST = "request"
    REPLY = "reply"
    COMMAND = "command"
    RESULT = "result"
    SAFETY = "safety"
    DECISION = "decision"
    OUTCOME = "outcome"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class StoredEvent:
    at: float
    kind: EventKind
    body: object


class Store:
    def __init__(self, path: Path) -> None:
        # It holds what the person asked and what was typed for them, which can include passwords.
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
        # SQLite gives new -wal and -shm files the same permissions; ones left from before are set here.
        for private in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
            if private.exists():
                os.chmod(private, 0o600)
        self._database = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._database:
            self._database.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._database.close()

    def _write(self, sql: str, values: tuple[object, ...]) -> int:
        with self._lock, self._database:
            return self._database.execute(sql, values).rowcount

    async def add_session(self, session_id: str, platform: str) -> None:
        values = (session_id, platform, time.time())
        await asyncio.to_thread(self._write, "INSERT INTO session VALUES (?, ?, ?)", values)

    async def add_event(self, session_id: str, kind: EventKind, body: object) -> None:
        text = json.dumps(to_jsonable_python(body), ensure_ascii=False)
        sql = "INSERT INTO event (session_id, at, kind, body) VALUES (?, ?, ?, ?)"
        await asyncio.to_thread(self._write, sql, (session_id, time.time(), kind.value, text))

    async def purge(self, older_than_days: float, keep: Collection[str] = ()) -> int:
        """Delete old sessions, except those in `keep`, which are still in use."""
        limit = time.time() - older_than_days * _DAY
        sql = """DELETE FROM session WHERE created_at < ?1
                 AND NOT EXISTS (SELECT 1 FROM event WHERE session_id = session.id AND at >= ?1)
                 AND id NOT IN (SELECT value FROM json_each(?2))"""
        removed = await asyncio.to_thread(self._write, sql, (limit, json.dumps(sorted(keep))))
        if removed:
            # Deleted pages are overwritten (secure_delete), but older copies stay in the log until this.
            await asyncio.to_thread(self._write, "PRAGMA wal_checkpoint(TRUNCATE)", ())
        return removed

    def events(self, session_id: str) -> list[StoredEvent]:
        sql = "SELECT at, kind, body FROM event WHERE session_id = ? ORDER BY id"
        with self._lock:
            rows = self._database.execute(sql, (session_id,)).fetchall()
        return [StoredEvent(at, EventKind(kind), json.loads(body)) for at, kind, body in rows]
