"""FastAPI service for the agent (runs next to the mock store on port 8200)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import httpx
import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from agent.config import load_settings
from agent.loop import Harness
from agent.models import get_model
from agent.report import build_report
from agent.review import ReviewError, ReviewRequest, apply_review
from agent.runs_db import RunsDB
from agent.store_client import StoreClient
from agent.trace import Tracer

router = APIRouter()


class StartRun(BaseModel):
    request: str = Field(
        min_length=3, examples=["Revenue is down about 20% recently. Find out why and fix it."]
    )


def harness(request: Request) -> Harness:
    return request.app.state.harness


H = Annotated[Harness, Depends(harness)]


def _run_or_404(h: Harness, run_id: str) -> dict[str, Any]:
    run = h.db.get_run(run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    return run


@router.post("/runs", status_code=202)
def start_run(body: StartRun, h: H) -> dict[str, str]:
    run_id = h.start(body.request)
    h.submit(h.investigate, run_id)
    return {"run_id": run_id, "status": "running"}


@router.get("/runs/{run_id}")
def get_run(run_id: str, h: H) -> dict[str, Any]:
    run = _run_or_404(h, run_id)
    proposals = h.db.proposals(run_id)
    return {
        "run_id": run["id"],
        "request": run["request"],
        "status": run["status"],
        "stage": run["stage"],
        "round": run["round"],
        "created_at": run["created_at"],
        "updated_at": run["updated_at"],
        "error": run["error"],
        "pending_proposals": [p for p in proposals if p["status"] == "pending"],
        "decided_proposals": [p for p in proposals if p["status"] != "pending"],
        "diagnosis": run["diagnosis"] if run["status"] != "running" else "",
        # Shown while reviewing: numbers in the diagnosis that no tool result backs up.
        "grounding": run["grounding"] if run["status"] != "running" else None,
    }


@router.get("/runs/{run_id}/events")
def get_events(run_id: str, h: H) -> list[dict[str, Any]]:
    _run_or_404(h, run_id)
    return h.db.events(run_id)


@router.post("/runs/{run_id}/review")
def review(run_id: str, body: ReviewRequest, h: H) -> dict[str, Any]:
    client = StoreClient(h.http, on_retry=Tracer(h.db, run_id).store_retry_hook)
    try:
        nxt = apply_review(h.db, client, run_id, body)
    except ReviewError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    if nxt == "investigate":
        h.submit(h.investigate, run_id)
    elif nxt == "execute":
        h.submit(h.execute, run_id)
    return {"run_id": run_id, "next": nxt, "status": h.db.get_run(run_id)["status"]}


@router.get("/runs/{run_id}/report")
def get_report(run_id: str, h: H) -> dict[str, Any]:
    run = _run_or_404(h, run_id)
    if run["status"] not in ("completed", "failed"):
        raise HTTPException(409, f"run is {run['status']}; the report exists once it finishes")
    if run["report"] is None:  # e.g. a run migrated from an earlier version without one
        return build_report(run, h.db.proposals(run_id), h.db.events(run_id))
    return run["report"]


def _default_harness() -> Harness:
    s = load_settings()
    http = httpx.Client(base_url=s.store_url, timeout=10.0)
    return Harness(get_model(s), RunsDB(s.db_path), http, max_steps=s.max_agent_steps)


def create_app(h: Harness | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.harness = h or _default_harness()
        app.state.harness.recover()  # resume runs a previous process left mid-phase
        yield

    app = FastAPI(title="Store Operations Agent", version="0.1.0", lifespan=lifespan)
    app.include_router(router)
    return app


def run() -> None:
    port = int(os.environ.get("AGENT_API_PORT", "8200"))
    uvicorn.run(create_app(), host="127.0.0.1", port=port)


if __name__ == "__main__":
    run()
