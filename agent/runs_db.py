"""Durable run state in SQLite: runs, proposed changes, and the ordered event log.

Everything a run needs to continue (conversation, proposals, decisions, results) is written
here after every step, so a run paused for review survives a server restart.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, request TEXT NOT NULL, status TEXT NOT NULL, stage TEXT NOT NULL,
  round INTEGER NOT NULL DEFAULT 1, messages TEXT NOT NULL DEFAULT '[]',
  diagnosis TEXT NOT NULL DEFAULT '', grounding TEXT, report TEXT, error TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS proposals (
  id TEXT PRIMARY KEY, run_id TEXT NOT NULL, round INTEGER NOT NULL, tool TEXT NOT NULL,
  args TEXT NOT NULL, reason TEXT NOT NULL, evidence TEXT NOT NULL,
  warnings TEXT NOT NULL DEFAULT '[]', facts TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending',
  final_args TEXT, comment TEXT, started_at TEXT, result TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
  run_id TEXT NOT NULL, seq INTEGER NOT NULL, ts TEXT NOT NULL, type TEXT NOT NULL,
  payload TEXT NOT NULL, PRIMARY KEY (run_id, seq)
);
"""
_JSON_COLUMNS = (
    "messages",
    "grounding",
    "report",
    "args",
    "warnings",
    "facts",
    "final_args",
    "result",
    "payload",
)


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class RunsDB:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """All statements inside commit together or not at all (and no other thread interleaves)."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    # Runs
    def create_run(self, request: str) -> str:
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        ts = now()
        self._exec(
            "INSERT INTO runs (id, request, status, stage, created_at, updated_at) "
            "VALUES (?, ?, 'running', 'investigating', ?, ?)",
            (run_id, request, ts, ts),
        )
        return run_id

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._exec("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return _decode(row) if row else None

    def update_run(self, run_id: str, **fields: Any) -> None:
        fields["updated_at"] = now()
        cols = ", ".join(f"{k} = ?" for k in fields)
        self._exec(f"UPDATE runs SET {cols} WHERE id = ?", (*map(_encode, fields.values()), run_id))

    def runs_with_status(self, *statuses: str) -> list[str]:
        marks = ", ".join("?" * len(statuses))
        rows = self._exec(f"SELECT id FROM runs WHERE status IN ({marks})", statuses).fetchall()
        return [r["id"] for r in rows]

    # Proposals
    def add_proposal(self, run_id: str, round_no: int, tool: str, args: dict, **extra: Any) -> str:
        pid = f"P-{uuid.uuid4().hex[:6]}"
        self._exec(
            "INSERT INTO proposals (id, run_id, round, tool, args, reason, evidence, warnings, "
            "facts, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                pid,
                run_id,
                round_no,
                tool,
                _encode(args),
                extra.get("reason", ""),
                extra.get("evidence", ""),
                _encode(extra.get("warnings", [])),
                _encode(extra.get("facts", {})),
                now(),
            ),
        )
        return pid

    def proposals(self, run_id: str, status: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM proposals WHERE run_id = ?", (run_id,)
        if status:
            sql, params = sql + " AND status = ?", (run_id, status)
        return [_decode(r) for r in self._exec(sql + " ORDER BY created_at", params).fetchall()]

    def claim_write(self, proposal_id: str) -> bool:
        """Atomically mark an approved write as started. Only one worker can ever win it."""
        cur = self._exec(
            "UPDATE proposals SET started_at = ? "
            "WHERE id = ? AND started_at IS NULL AND result IS NULL",
            (now(), proposal_id),
        )
        return cur.rowcount == 1

    def update_proposal(self, proposal_id: str, **fields: Any) -> None:
        cols = ", ".join(f"{k} = ?" for k in fields)
        values = (*map(_encode, fields.values()), proposal_id)
        self._exec(f"UPDATE proposals SET {cols} WHERE id = ?", values)

    # Events
    def add_event(self, run_id: str, type_: str, payload: dict[str, Any]) -> None:
        with self._lock:
            seq = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
            self._conn.execute(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
                (run_id, seq, now(), type_, json.dumps(payload, default=str)),
            )

    def events(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._exec("SELECT * FROM events WHERE run_id = ? ORDER BY seq", (run_id,))
        return [_decode(r) for r in rows.fetchall()]


def _encode(value: Any) -> Any:
    return json.dumps(value, default=str) if isinstance(value, dict | list) else value


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    out = dict(row)
    for col in _JSON_COLUMNS:
        if out.get(col) is not None and col in out:
            out[col] = json.loads(out[col])
    return out
