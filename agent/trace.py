"""Structured trace: every step of a run becomes one ordered JSON event in the runs DB.

Event types: run_started, model_call (latency_ms, input/output tokens), tool_call (input,
output, latency_ms), policy_decision (allow/ask/block + reasons), store_retry,
proposal_created, review_decision, write_result, run_finished, error.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from agent.runs_db import RunsDB


class Tracer:
    def __init__(self, db: RunsDB, run_id: str) -> None:
        self.db = db
        self.run_id = run_id

    def emit(self, type_: str, **payload: Any) -> None:
        self.db.add_event(self.run_id, type_, payload)

    @contextmanager
    def timed(self) -> Iterator[dict[str, Any]]:
        """`with tracer.timed() as t:` ... then t["latency_ms"] holds the elapsed time."""
        box: dict[str, Any] = {}
        start = time.perf_counter()
        try:
            yield box
        finally:
            box["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)

    def store_retry_hook(self, method: str, path: str, attempt: int, wait: float, why: str) -> None:
        self.emit("store_retry", method=method, path=path, attempt=attempt, wait_s=wait, why=why)
