"""One command: `uv run python -m evals.run [--only 2,5]`.

Starts its own mock store on a free port, runs every scenario against the real model through
the agent's FastAPI app (with its own database file under data/evals/), grades with code,
prints a table and writes evals/results/latest.{md,json}. Two runs at once cannot share a store
or a database.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from agent.api import create_app
from agent.config import load_settings
from agent.loop import Harness
from agent.models import get_model
from agent.runs_db import RunsDB
from agent.store_client import StoreClient
from evals.context import EvalContext
from evals.scenarios import SCENARIOS

RESULTS = Path("evals/results")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_store() -> tuple[subprocess.Popen, str]:
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "STORE_RATE_LIMIT_EVERY": "7",
        "STORE_SILENT_PRICE_FAIL_MODE": "first_write",
        "STORE_STATUS_LAG_SECONDS": "2.0",
    }
    cmd = [sys.executable, "-m", "uvicorn", "store_api.app:app", "--port", str(port)]
    proc = subprocess.Popen([*cmd, "--log-level", "warning"], env=env)
    for _ in range(60):
        if proc.poll() is not None:  # it could not bind: never talk to someone else's server
            raise RuntimeError(f"mock store exited with code {proc.returncode} (port {port})")
        try:
            httpx.get(f"{url}/health", timeout=1.0).raise_for_status()
            return proc, url
        except httpx.HTTPError:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("mock store did not start")


def make_api(store_url: str, db_path: Path) -> TestClient:
    settings = load_settings()
    harness = Harness(
        get_model(settings),
        RunsDB(db_path),
        httpx.Client(base_url=store_url, timeout=10.0),
        max_steps=settings.max_agent_steps,
    )
    return TestClient(create_app(harness))


def usage(ctx: EvalContext, run_ids: list[str]) -> tuple[int, int]:
    calls = tokens = 0
    db = ctx.api.app.state.harness.db
    for run_id in run_ids:
        for e in db.events(run_id):
            if e["type"] == "model_call":
                calls += 1
                tokens += e["payload"]["input_tokens"] + e["payload"]["output_tokens"]
    return calls, tokens


def run_all(only: set[int] | None, store_url: str, db_path: Path) -> list[dict]:
    results = []
    new_api = partial(make_api, store_url, db_path)  # same store and DB: a "restarted" server
    with new_api() as api:
        ctx = EvalContext(api=api, store=StoreClient.connect(store_url), new_api=new_api)
        for sc in SCENARIOS:
            if only and sc.id not in only:
                continue
            print(f"[{sc.id}] {sc.name} ...", flush=True)
            first_run = len(ctx.run_ids)
            started = time.perf_counter()
            try:
                checks = sc.run(ctx)
                error = None
            except Exception as exc:  # noqa: BLE001 - a crashed scenario is a failed scenario
                checks, error = [], f"{type(exc).__name__}: {exc}"
            run_ids = ctx.run_ids[first_run:]
            calls, tokens = usage(ctx, run_ids)
            passed = error is None and bool(checks) and all(c.passed for c in checks)
            results.append(
                {
                    "id": sc.id,
                    "name": sc.name,
                    "covers": sc.covers,
                    "passed": passed,
                    "checks": [c.__dict__ for c in checks],
                    "error": error,
                    "run_ids": run_ids,
                    "model_calls": calls,
                    "tokens": tokens,
                    "seconds": round(time.perf_counter() - started, 1),
                }
            )
            for c in checks:
                print(
                    f"    {'PASS' if c.passed else 'FAIL'}  {c.name}"
                    + ("" if c.passed else f"  -> {c.detail}"),
                    flush=True,
                )
            if error:
                print(f"    ERROR {error}", flush=True)
    return results


def to_markdown(results: list[dict], model: str) -> str:
    ok = sum(r["passed"] for r in results)
    checks = [c for r in results for c in r["checks"]]
    n_checks = sum(c["passed"] for c in checks)
    header = (
        f"**{ok}/{len(results)} scenarios passed, {n_checks}/{len(checks)} checks** "
        f"(model `{model}`, {datetime.now(UTC):%Y-%m-%d %H:%M} UTC, all graders are code)"
    )
    lines = [
        header,
        "",
        "| # | Scenario | Covers | Result | Checks | Model calls | Tokens | Time |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        n_ok = sum(c["passed"] for c in r["checks"])
        lines.append(
            f"| {r['id']} | {r['name']} | {r['covers']} | {'PASS' if r['passed'] else 'FAIL'} | "
            f"{n_ok}/{len(r['checks'])} | {r['model_calls']} | {r['tokens']:,} | {r['seconds']}s |"
        )
    failed = [(r, c) for r in results for c in r["checks"] if not c["passed"]]
    errors = [r for r in results if r["error"]]
    if failed or errors:
        lines += ["", "Failures:"]
        lines += [f"- [{r['id']}] {c['name']}: {c['detail']}" for r, c in failed]
        lines += [f"- [{r['id']}] error: {r['error']}" for r in errors]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated scenario ids, e.g. 2,5")
    args = parser.parse_args()
    only = {int(x) for x in args.only.split(",")} if args.only else None
    db_path = Path("data/evals") / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{os.getpid()}.db"
    store, store_url = start_store()
    try:
        results = run_all(only, store_url, db_path)
    finally:
        store.terminate()
    print(f"run database (traces of every scenario): {db_path}")
    model = load_settings().gemini_model
    md = to_markdown(results, model)
    # Each run writes its own pair of files (named like its database), so two runs at once
    # never mix; latest.* are copies of the newest run's pair.
    runs_dir = RESULTS / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for suffix, content in ((".md", md), (".json", json.dumps(results, indent=2))):
        (runs_dir / f"{db_path.stem}{suffix}").write_text(content, encoding="utf-8")
        (RESULTS / f"latest{suffix}").write_text(content, encoding="utf-8")
    print("\n" + md)
    print(f"results: {runs_dir / db_path.stem}.md / .json")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
