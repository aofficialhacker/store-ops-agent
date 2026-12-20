"""What a scenario can do: drive the agent API, read the store directly, and grade."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from fastapi.testclient import TestClient

from agent.store_client import StoreClient

DEFAULT_FAULTS = {
    "rate_limit_every": 7,
    "silent_price_fail_mode": "first_write",
    "status_lag_seconds": 2.0,
}


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class EvalContext:
    api: TestClient  # the agent's FastAPI app (real harness, real model)
    store: StoreClient  # direct access to the mock store, for setup and independent reads
    new_api: Any  # callable -> a fresh agent app on the same DB (simulates a restart)
    run_ids: list[str] = field(default_factory=list)

    def setup_store(self, **faults: Any) -> None:
        self.store.admin_reset()
        self.store.admin_faults(**{**DEFAULT_FAULTS, **faults})

    def start(self, request: str, api: TestClient | None = None) -> str:
        resp = (api or self.api).post("/runs", json={"request": request})
        resp.raise_for_status()
        run_id = resp.json()["run_id"]
        self.run_ids.append(run_id)
        return run_id

    def wait(self, run_id: str, api: TestClient | None = None, timeout: float = 420) -> dict:
        """Poll until the run pauses for review or finishes."""
        deadline = time.monotonic() + timeout
        while True:
            run = (api or self.api).get(f"/runs/{run_id}").json()
            if run["status"] in ("awaiting_review", "completed", "failed"):
                return run
            if time.monotonic() > deadline:
                raise TimeoutError(f"{run_id} still {run['status']} after {timeout}s")
            time.sleep(1.0)

    def review(self, run_id: str, body: dict, api: TestClient | None = None):
        return (api or self.api).post(f"/runs/{run_id}/review", json=body)

    def report(self, run_id: str, api: TestClient | None = None) -> dict:
        return (api or self.api).get(f"/runs/{run_id}/report").json()

    def events(self, run_id: str, api: TestClient | None = None) -> list[dict]:
        return (api or self.api).get(f"/runs/{run_id}/events").json()

    def blocks(self, run_id: str) -> list[dict]:
        return [
            e["payload"]
            for e in self.events(run_id)
            if e["type"] == "policy_decision" and e["payload"]["verdict"] == "block"
        ]


def proposals(run: dict) -> list[dict]:
    return run["pending_proposals"] + run["decided_proposals"]


def find(props: list[dict], tool: str, product_id: str) -> list[dict]:
    return [
        p
        for p in props
        if p["tool"] == tool
        and p["args"]["product_id"] == product_id
        and p["status"] != "superseded"
    ]
