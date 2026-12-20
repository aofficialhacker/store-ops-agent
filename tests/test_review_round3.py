"""Regression tests for the third review round: each reproduces a finding and proves the fix."""

from __future__ import annotations

import json
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient
from test_harness import FINAL, FakeTime, ScriptedModel, W, make, start
from test_review_round2 import MockStore

from agent.analysis import SqlError, SqlSandbox
from agent.api import create_app
from agent.executor import Executor
from agent.grounding import check_grounding, grounding_sources
from agent.loop import Harness
from agent.runs_db import RunsDB
from agent.store_client import StoreClient, _detail
from evals.scenarios import _has_num, _hike, _line, _order_open
from store_api.app import create_app as create_store
from store_api.models import FaultConfig

PRICE = {"product_id": "SKU-001", "price": 99.0, "reason": "[P-1] revert"}


class LoggingStore(MockStore):
    """MockStore plus a change log and the extra failure modes of round 3."""

    def __init__(self, mode: str) -> None:
        super().__init__(mode)
        self.history: list[dict] = []
        self.product_gets = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        if method == "GET" and path == "/change-history":
            return httpx.Response(200, json=self.history)
        if method == "GET" and path.startswith("/products/"):
            self.product_gets += 1
            if self.mode == "recheck_fails" and self.patches >= 1:
                raise httpx.ConnectError("store went away")
            if self.mode == "empty_first_get" and self.product_gets == 1:
                return httpx.Response(200, content=b"")
        if method == "POST" and path == "/restock-orders" and self.mode == "post_returns_empty":
            super().handler(request)
            return httpx.Response(201, json={})
        return super().handler(request)

    def _patch(self, body: dict) -> httpx.Response:
        self.patches += 1
        if self.mode == "timeout_once":
            raise httpx.ReadTimeout("no answer")
        if self.mode in ("recheck_fails", "429_then_ok") and self.patches == 1:
            return httpx.Response(429, json={"detail": "slow"}, headers={"Retry-After": "1"})
        old = self.product["price"]
        self.product["price"] = body["price"]
        self.history.append(
            {
                "id": f"CHG-{len(self.history) + 5:03d}",
                "product_id": "SKU-001",
                "field": "price",
                "old_value": str(old),
                "new_value": str(body["price"]),
                "note": body["reason"],
                "actor": "agent",
                "timestamp": "t",
            }
        )
        if self.mode == "revert_after_patch":  # a colleague instantly sets it back
            self.product["price"] = old
            self.history.append(
                {
                    "id": "CHG-099",
                    "product_id": "SKU-001",
                    "field": "price",
                    "old_value": str(body["price"]),
                    "new_value": str(old),
                    "note": "colleague",
                    "actor": "maya",
                    "timestamp": "t",
                }
            )
        return httpx.Response(200, json={"accepted": True})


def _exec(mode: str) -> tuple[Executor, LoggingStore]:
    store = LoggingStore(mode)
    http = httpx.Client(transport=httpx.MockTransport(store.handler), base_url="http://mock")
    t = FakeTime()
    return Executor(StoreClient(http, sleep=t.sleep), sleep=t.sleep, clock=t.clock), store


# 1. A retry never undoes a colleague who set the old price back
def test_retry_does_not_undo_a_reversal():
    ex, store = _exec("revert_after_patch")
    r = ex.execute("update_price", PRICE)
    assert r.outcome == "failed" and "changed back" in r.detail
    assert store.patches == 1 and store.product["price"] == 139.0


# 4. A failed re-check before an automatic resend is "not resent", not "rejected"
def test_failed_recheck_is_not_resent():
    ex, store = _exec("recheck_fails")
    r = ex.execute("update_price", PRICE)
    assert r.outcome == "failed" and "could not re-check" in r.detail
    assert "rejected" not in r.detail and store.patches == 1


# 5. A lost response is never followed by another send
def test_lost_response_is_not_resent():
    ex, store = _exec("timeout_once")
    r = ex.execute("update_price", PRICE)
    assert r.outcome == "unknown" and "NOT resent" in r.detail
    assert store.patches == 1


# 16. Automatic resends are counted
def test_http_sends_count_the_automatic_resend():
    ex, _ = _exec("429_then_ok")
    r = ex.execute("update_price", PRICE)
    assert r.outcome == "succeeded" and r.attempts == 1 and r.http_sends == 2


# 15. An unreadable reply to a read is retried
def test_unreadable_read_is_retried():
    ex, _ = _exec("empty_first_get")
    assert ex.execute("update_price", PRICE).outcome == "succeeded"


# 6 + 7. Orders are judged by every order with the tag; an odd POST reply is looked up
def test_duplicate_tag_on_the_normal_path_is_not_success():
    ex, store = _exec("normal")
    store.orders.append(
        {
            "id": "RO-002",
            "product_id": "SKU-001",
            "quantity": 10,
            "unit_cost": 42.0,
            "total_cost": 420.0,
            "status": "open",
            "created_at": "x",
            "reason": "[P-2] restock",
        }
    )
    r = ex.execute(
        "create_restock_order", {"product_id": "SKU-001", "quantity": 10, "reason": "[P-2] restock"}
    )
    assert r.outcome == "failed" and "2 orders carry this tag" in r.detail


def test_order_reply_without_an_id_is_looked_up_by_tag():
    ex, store = _exec("post_returns_empty")
    r = ex.execute(
        "create_restock_order", {"product_id": "SKU-001", "quantity": 10, "reason": "[P-3] restock"}
    )
    assert r.outcome == "succeeded" and len(store.orders) == 1


def test_error_detail_survives_a_json_list():
    assert _detail(httpx.Response(502, json=[1, 2])) == "[1, 2]"


def _recovering(tool: str, args: dict, baseline: dict | None, before_restart, faults=None):
    t = FakeTime()
    store_http = TestClient(
        create_store(
            faults
            or FaultConfig(rate_limit_every=0, silent_price_fail_mode="off", status_lag_seconds=0),
            clock=t.clock,
        )
    )
    db = RunsDB(":memory:")
    run_id = db.create_run("x")
    pid = db.add_proposal(run_id, 1, tool, args, reason="fix", evidence="the query")
    db.update_proposal(pid, status="approved")
    assert db.claim_write(pid, baseline)
    client = StoreClient(store_http)
    before_restart(client, pid)
    db.update_run(run_id, status="executing", stage="executing")
    h = Harness(None, db, store_http, sleep=t.sleep, clock=t.clock)
    h.submit = lambda fn, rid: fn(rid)
    h.recover()
    return db.get_run(run_id)["report"]["changes"][0], client


# 2. After a restart, a price is resent only if the store still shows the value seen before
def test_restart_does_not_resend_over_a_change_made_after_the_claim():
    def colleague(client, _pid):
        client.set_price("SKU-001", 125.0, "colleague")  # our write never landed

    change, client = _recovering(
        "update_price", {"product_id": "SKU-001", "price": 99.0}, {"value": 139.0}, colleague
    )
    assert change["outcome"] == "failed" and "NOT re-applied" in change["detail"]
    assert client.get_product("SKU-001")["price"] == 125.0


def test_restart_resends_when_nothing_changed():
    change, client = _recovering(
        "update_price",
        {"product_id": "SKU-001", "price": 99.0},
        {"value": 139.0},
        lambda c, p: None,
    )
    assert change["outcome"] == "succeeded" and client.get_product("SKU-001")["price"] == 99.0


# 3. After a restart, a status change that is not visible yet is unknown, never resent
def test_restart_never_resends_a_status_change():
    def sent_but_lagging(client, pid):
        client.set_status("SKU-014", "active", f"[{pid}] fix")  # visible only after 10 s

    faults = FaultConfig(rate_limit_every=0, status_lag_seconds=10.0)
    change, _ = _recovering(
        "update_status",
        {"product_id": "SKU-014", "status": "active"},
        {"value": "hidden"},
        sent_but_lagging,
        faults,
    )
    assert change["outcome"] == "unknown" and "NOT resent" in change["detail"]


# 14. A value someone else set is not claimed as ours
def test_restart_does_not_claim_someone_elses_change():
    def colleague(client, _pid):
        client.set_price("SKU-001", 99.0, "colleague")

    change, _ = _recovering(
        "update_price", {"product_id": "SKU-001", "price": 99.0}, {"value": 139.0}, colleague
    )
    assert change["outcome"] == "succeeded" and "author unconfirmed" in change["detail"]


# 7. One write that crashes unexpectedly does not stop the others
def test_unexpected_error_in_one_write_does_not_stop_the_rest(monkeypatch):
    real = Executor.execute

    def flaky(self, tool, args):
        if tool == "update_price":
            raise KeyError("price")
        return real(self, tool, args)

    monkeypatch.setattr(Executor, "execute", flaky)
    turns = [
        [W("update_price", "SKU-001", price=99.0), W("update_status", "SKU-014", status="active")],
        FINAL,
    ]
    with make(turns)[0] as api:
        run_id = start(api)
        api.post(f"/runs/{run_id}/review", json={"approve_all": True, "round": 1})
        report = api.get(f"/runs/{run_id}/report").json()
    outcomes = {c["product_id"]: c["outcome"] for c in report["changes"]}
    assert outcomes == {"SKU-001": "unknown", "SKU-014": "succeeded"}


# 8. A failure is recorded in one step
def test_fail_records_error_report_and_status_together():
    db = RunsDB(":memory:")
    run_id = db.create_run("x")
    h = Harness(None, db, None)
    h.fail(run_id, RuntimeError("boom"))
    run = db.get_run(run_id)
    assert run["status"] == "failed" and run["report"]["error"] == "RuntimeError: boom"
    assert run["report"]["overall_status"] == "error"


# 19. With nothing to review, writes still go to the execution workers
def test_execution_is_always_submitted_to_the_execution_workers():
    api, _, _ = make(["## Findings\nNothing needs changing."])  # no proposals, no numbers
    calls = []
    with api:
        h = api.app.state.harness
        h.submit = lambda fn, rid: (calls.append(getattr(fn, "__name__", "")), fn(rid))
        start(api)
    assert calls[:2] == ["investigate", "execute"]


# 9 + 10. Scaled numbers, scaled ranges, scientific notation, and SQL cut notes
def test_more_number_formats():
    assert check_grounding("Sales $1.5 Million", [1.5])["ungrounded"] == ["$1.5 Million"]
    assert check_grounding("Sales $1.5 Million", [1500000])["grounded"]
    assert check_grounding("Between 1k-9k units", [1000])["ungrounded"] == ["9k"]
    assert check_grounding("About 3e6 views", [3])["ungrounded"] == ["3e6"]
    assert check_grounding("About 3e6 views", [3000000])["grounded"]


def test_sql_cut_note_is_not_evidence():
    events = [
        {
            "type": "tool_call",
            "payload": {
                "tool": "run_sql",
                "output": {
                    "result": {
                        "columns": ["note"],
                        "rows": [["abc...[cut, 6789 chars]"]],
                        "row_count": 1,
                    }
                },
            },
        }
    ]
    ev = grounding_sources({"request": "x"}, [], events)
    assert check_grounding("It cost $6789", ev)["ungrounded"] == ["$6789"]


# 11. Wide headers cannot slip past the size cap
def test_wide_headers_are_refused():
    aliases = ", ".join(f'1 AS "{"c" * 95}{i:04d}"' for i in range(200))
    with pytest.raises(SqlError, match="column headers alone"):
        SqlSandbox({}).run(f"SELECT {aliases} WHERE 0")


# 12 + 17. Graders: wording direction, negation, scale, headings
def test_graders_round3():
    assert not _hike("SKU-001 fell to $99 from $139 on Nov 20.", 99, 139)
    assert _hike("pricing_sync_bot raised it to $139 from $99", 99, 139)
    assert _hike("raised the price from `99.00` to `139.00` via CHG-003", 99, 139)
    assert not _order_open("RO-002 is no longer open.", "RO-002")
    assert not _has_num("RO-002, 300k units", 300)
    section = _line("### SKU-001\n- Price rose from $99 to $139.", "SKU-001")
    assert "rose" in section and _hike(section, 99, 139)


# 13. A migrated run without a report still has a report page
def test_report_is_built_when_missing(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE runs (id TEXT PRIMARY KEY, request TEXT NOT NULL, status TEXT NOT NULL,"
        " stage TEXT NOT NULL, round INTEGER NOT NULL DEFAULT 1, messages TEXT NOT NULL DEFAULT"
        " '[]', diagnosis TEXT NOT NULL DEFAULT '', report TEXT, error TEXT, created_at TEXT NOT"
        " NULL, updated_at TEXT NOT NULL);"
        "INSERT INTO runs VALUES ('r1','x','reviewing','reviewing',1,'[]','',NULL,NULL,'t','t');"
    )
    con.commit()
    con.close()
    h = Harness(ScriptedModel([]), RunsDB(path), None)
    h.submit = lambda fn, rid: fn(rid)
    with TestClient(create_app(h)) as api:
        resp = api.get("/runs/r1/report")
    assert resp.status_code == 200 and resp.json()["overall_status"] == "error"
    assert json.dumps(resp.json())  # a plain JSON report
