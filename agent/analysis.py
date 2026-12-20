"""Read-only SQL over a snapshot of the store, so the model computes numbers instead of guessing.

At run start the store's products, daily metrics, change history and restock orders are
fetched through the API into an in-memory SQLite database. The model may then run one
SELECT / WITH statement at a time.

Protects against: any write or schema change (authorizer allows only reads and functions,
plus PRAGMA query_only), ATTACH of files, PRAGMAs, extension loading (off by default),
more than one statement per call, runaway queries (stopped after `time_limit_s`), and huge
results flooding the prompt (capped at `max_rows` rows, `max_cell_chars` per cell and
`max_result_chars` in total, since one row can carry a lot, e.g. group_concat).
Does NOT protect against: a wrong but valid query (the model can still ask the wrong
question), the snapshot going stale while the run is paused, or memory use inside the time
limit. It is a guard for a trusted model on read-only data, not a sandbox for hostile code.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any

from agent.store_client import StoreClient

_TABLES = {
    "products": (
        "id TEXT PRIMARY KEY, name TEXT, category TEXT, price REAL, unit_cost REAL, "
        "stock INTEGER, status TEXT, supplier_max_restock INTEGER"
    ),
    "daily_metrics": (
        "date TEXT, product_id TEXT, page_views INTEGER, add_to_carts INTEGER, "
        "orders INTEGER, revenue REAL"
    ),
    "change_history": (
        "id TEXT, timestamp TEXT, product_id TEXT, actor TEXT, field TEXT, "
        "old_value TEXT, new_value TEXT, note TEXT"
    ),
    "restock_orders": (
        "id TEXT, product_id TEXT, quantity INTEGER, unit_cost REAL, total_cost REAL, "
        "status TEXT, created_at TEXT, reason TEXT"
    ),
}

_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)


class SqlError(Exception):
    pass


class SqlSandbox:
    def __init__(
        self,
        data: dict[str, list[dict]],
        time_limit_s: float = 2.0,
        max_rows: int = 200,
        max_cell_chars: int = 500,
        max_result_chars: int = 20_000,
    ) -> None:
        self.time_limit_s = time_limit_s
        self.max_rows = max_rows
        self.max_cell_chars = max_cell_chars
        self.max_result_chars = max_result_chars
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        for table, columns in _TABLES.items():
            self._conn.execute(f"CREATE TABLE {table} ({columns})")
            names = [c.split()[0] for c in columns.split(", ")]
            rows = [tuple(r.get(n) for n in names) for r in data.get(table, [])]
            marks = ", ".join("?" * len(names))
            self._conn.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
        self._conn.commit()
        self._conn.execute("PRAGMA query_only = ON")
        self._conn.set_authorizer(_authorize)

    @classmethod
    def from_store(cls, client: StoreClient, **kwargs: Any) -> SqlSandbox:
        return cls(
            {
                "products": client.list_products(),
                "daily_metrics": client.metrics(),
                "change_history": client.change_history(),
                "restock_orders": client.restock_orders(),
            },
            **kwargs,
        )

    @staticmethod
    def schema() -> str:
        return "\n".join(f"{t}({c})" for t, c in _TABLES.items())

    def run(self, sql: str) -> dict[str, Any]:
        head = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
        if head not in ("SELECT", "WITH"):
            raise SqlError("only a single SELECT or WITH query is allowed")
        deadline = time.monotonic() + self.time_limit_s
        with self._lock:
            self._conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
            try:
                cur = self._conn.execute(sql)
                rows = cur.fetchmany(self.max_rows + 1)
            except sqlite3.Error as exc:
                timed_out = "interrupted" in str(exc)
                why = f"stopped after {self.time_limit_s}s" if timed_out else str(exc)
                raise SqlError(why) from exc
            finally:
                self._conn.set_progress_handler(None, 0)
        columns = [_cap_cell(d[0], 100) for d in cur.description or []]
        truncated = len(rows) > self.max_rows or any(
            c != d[0] for c, d in zip(columns, cur.description or [], strict=False)
        )
        kept: list[list[Any]] = []
        size = len(json.dumps(columns)) + 100  # headers and the result's own keys count too
        if size > self.max_result_chars:
            raise SqlError(
                f"the column headers alone exceed {self.max_result_chars} characters; "
                "select fewer or shorter columns"
            )
        for row in rows[: self.max_rows]:
            capped = [_cap_cell(v, self.max_cell_chars) for v in row]
            truncated = truncated or capped != list(row)
            size += len(json.dumps(capped, default=str))
            if size > self.max_result_chars:  # one row can hold a lot (group_concat)
                truncated = True
                break
            kept.append(capped)
        return {"columns": columns, "rows": kept, "row_count": len(kept), "truncated": truncated}


def _cap_cell(value: Any, limit: int) -> Any:
    if isinstance(value, bytes):
        value = value.hex()
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + f"...[cut, {len(value)} chars]"
    return value


def _authorize(action: int, *_args: Any) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY
