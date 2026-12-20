"""Regression tests for the second review round: each reproduces a finding and proves the fix."""

from __future__ import annotations

import json
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient
from test_harness import FINAL, FakeTime, ScriptedModel, W, make, start

from agent.analysis import SqlSandbox
from agent.executor import Executor, check_orders
from agent.grounding import check_grounding, grounding_sources, mark_unverified
from agent.loop import Harness
from agent.models.base import ToolCall
from agent.runs_db import RunsDB
from agent.store_client import StoreClient
from agent.tools import ToolContext, dispatch
from agent.trace import Tracer
from evals.scenarios import _has_day, _has_num, _hike, _line, _order_open
from store_api.app import create_app as create_store
from store_api.models import FaultConfig

TWO = [[W("update_price", "SKU-001", price=99.0), W("update_status", "SKU-014", status="active")]]


def paused(turns=None):
    api, store, _ = make([*(turns or TWO), FINAL])
    api.__enter__()
    run_id = start(api)
    pend = {p["tool"]: p["id"] for p in api.get(f"/runs/{run_id}").json()["pending_proposals"]}
    return api, store, run_id, pend


# 1. "approve all" must name the round the reviewer looked at
def test_approve_all_needs_the_round_and_refuses_a_stale_one():
    api, _, run_id, _ = paused()
    assert api.post(f"/runs/{run_id}/review", json={"approve_all": True}).status_code == 422
    assert (
        api.post(f"/runs/{run_id}/review", json={"approve_all": True, "round": 2}).status_code
        == 409
    )
    assert len(api.get(f"/runs/{run_id}").json()["pending_proposals"]) == 2


# 8. true/false is not a number, and a value never rides on a non-edit decision
@pytest.mark.parametrize(
    "decision",
    [
        {"action": "edit", "value": True},
        {"action": "approve", "value": None},
    ],
)
def test_review_value_types_are_strict(decision):
    api, _, run_id, pend = paused()
    body = {"decisions": [{"proposal_id": pend["update_price"], **decision}]}
    assert api.post(f"/runs/{run_id}/review", json=body).status_code == 422


class MockStore:
    """A tiny fake store on httpx.MockTransport, to stage exact timing problems."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.product = {
            "id": "SKU-001",
            "name": "x",
            "category": "audio",
            "price": 139.0,
            "unit_cost": 42.0,
            "stock": 310,
            "status": "active",
            "supplier_max_restock": 500,
        }
        self.orders: list[dict] = []
        self.patches = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        if method == "GET" and path.startswith("/products/"):
            return httpx.Response(200, json=self.product)
        if method == "PATCH" and path.endswith("/price"):
            return self._patch(json.loads(request.content))
        if method == "POST" and path == "/restock-orders":
            body = json.loads(request.content)
            order = {
                "id": "RO-003",
                "product_id": body["product_id"],
                "quantity": body["quantity"],
                "unit_cost": 42.0,
                "total_cost": body["quantity"] * 42.0,
                "status": "open",
                "created_at": "x",
                "reason": body["reason"],
            }
            self.orders.append(order)
            return httpx.Response(201, json=order)
        if method == "GET" and path == "/restock-orders":
            if self.mode == "list_fails":
                raise httpx.ConnectError("store went away")
            return httpx.Response(200, json=self.orders)
        return httpx.Response(404, json={"detail": "nope"})

    def _patch(self, body: dict) -> httpx.Response:
        self.patches += 1
        if self.mode == "429_then_colleague" and self.patches == 1:
            self.product["price"] = 160.0  # a colleague moves the price during the wait
            return httpx.Response(429, json={"detail": "slow down"}, headers={"Retry-After": "1"})
        if self.mode == "timeouts":
            raise httpx.ReadTimeout("no answer")
        if self.mode == "empty_200":
            return httpx.Response(200, content=b"")
        self.product["price"] = body["price"]
        return httpx.Response(200, json={"accepted": True})


def _mock_executor(mode: str) -> tuple[Executor, MockStore]:
    store = MockStore(mode)
    http = httpx.Client(transport=httpx.MockTransport(store.handler), base_url="http://mock")
    t = FakeTime()
    return Executor(StoreClient(http, sleep=t.sleep), sleep=t.sleep, clock=t.clock), store


PRICE = {"product_id": "SKU-001", "price": 99.0, "reason": "[P-1] revert"}


# 2. The automatic resend after a 429 re-checks the store first
def test_429_resend_is_aborted_when_the_price_moved():
    ex, store = _mock_executor("429_then_colleague")
    r = ex.execute("update_price", PRICE)
    assert r.outcome == "failed"
    assert "changed by someone else to 160.00" in r.detail
    assert store.product["price"] == 160.0 and store.patches == 1


# 6. Lost or unreadable responses are reported as unknown, never as "store returned 200"
@pytest.mark.parametrize("mode", ["timeouts", "empty_200"])
def test_price_with_no_usable_response_is_unknown(mode):
    ex, _ = _mock_executor(mode)
    r = ex.execute("update_price", PRICE)
    assert r.outcome == "unknown"
    assert "may still land" in r.detail
    assert "returned 200" not in r.detail


# 5. The order went through but the check-read failed: unknown, not "rejected"
def test_failed_verification_read_is_unknown_not_rejected():
    ex, store = _mock_executor("list_fails")
    r = ex.execute(
        "create_restock_order", {"product_id": "SKU-001", "quantity": 10, "reason": "[P-2] restock"}
    )
    assert r.outcome == "unknown"
    assert "rejected" not in r.detail and "could not be verified" in r.detail
    assert len(store.orders) == 1


# 15. Two orders with one tag are not "verified"
def test_two_orders_with_one_tag_are_not_success():
    orders = [
        {"id": f"RO-00{i}", "quantity": 150, "status": "open", "total_cost": 4200.0} for i in (3, 4)
    ]
    outcome, detail, _ = check_orders(orders, 150)
    assert outcome == "failed" and "$8,400.00" in detail


# 4. After a restart, a write that already landed is not re-applied over a later change
def test_restart_does_not_overwrite_a_later_change():
    t = FakeTime()
    store_http = TestClient(
        create_store(
            FaultConfig(rate_limit_every=0, silent_price_fail_mode="off", status_lag_seconds=0),
            clock=t.clock,
        )
    )
    db = RunsDB(":memory:")
    run_id = db.create_run("x")
    pid = db.add_proposal(
        run_id,
        1,
        "update_price",
        {"product_id": "SKU-001", "price": 99.0},
        reason="revert",
        evidence="the query",
    )
    db.update_proposal(pid, status="approved")
    assert db.claim_write(pid)
    client = StoreClient(store_http)
    client.set_price("SKU-001", 99.0, f"[{pid}] revert")  # landed, then the process crashed
    client.set_price("SKU-001", 125.0, "colleague")
    db.update_run(run_id, status="executing", stage="executing")
    h = Harness(None, db, store_http, sleep=t.sleep, clock=t.clock)
    h.submit = lambda fn, rid: fn(rid)
    h.recover()
    change = db.get_run(run_id)["report"]["changes"][0]
    assert change["outcome"] == "failed" and "not re-applied" in change["detail"]
    assert client.get_product("SKU-001")["price"] == 125.0


# 3. A database made by an earlier version is upgraded, and a half-saved review is not executed
def test_old_database_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE runs (id TEXT PRIMARY KEY, request TEXT NOT NULL, status TEXT NOT NULL,"
        " stage TEXT NOT NULL, round INTEGER NOT NULL DEFAULT 1, messages TEXT NOT NULL DEFAULT"
        " '[]', diagnosis TEXT NOT NULL DEFAULT '', report TEXT, error TEXT, created_at TEXT NOT"
        " NULL, updated_at TEXT NOT NULL);"
        "CREATE TABLE proposals (id TEXT PRIMARY KEY, run_id TEXT NOT NULL, round INTEGER NOT"
        " NULL, tool TEXT NOT NULL, args TEXT NOT NULL, reason TEXT NOT NULL, evidence TEXT NOT"
        " NULL, warnings TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'pending',"
        " final_args TEXT, comment TEXT, started_at TEXT, result TEXT, created_at TEXT NOT NULL);"
        "INSERT INTO runs VALUES ('r1','x','reviewing','reviewing',1,'[]','',NULL,NULL,'t','t');"
    )
    con.commit()
    con.close()
    db = RunsDB(path)
    db.update_run("r1", grounding={"grounded": True})
    run = db.get_run("r1")
    assert run["grounding"] == {"grounded": True}
    assert run["status"] == "failed"  # nothing pending: never executed from a half-saved review


# 9. Numbers in a proposal's reason/evidence are checked too
def test_made_up_evidence_gets_a_warning():
    t = FakeTime()
    client = StoreClient(TestClient(create_store(FaultConfig(rate_limit_every=0), clock=t.clock)))
    db = RunsDB(":memory:")
    run_id = db.create_run("fix it")
    ctx = ToolContext(run_id, 1, client, SqlSandbox({}), db, Tracer(db, run_id))
    call = ToolCall(
        "c1",
        "create_restock_order",
        {
            "product_id": "SKU-008",
            "quantity": 150,
            "reason": "restock",
            "evidence": "Lost 88888 orders",
        },
    )
    out = dispatch(ctx, call)
    assert any("88888" in w for w in out["warnings"])
    assert any("88888" in w for w in db.proposals(run_id)[0]["warnings"])


def _events(*outputs):
    return [
        {"type": "tool_call", "payload": {"tool": tool, "output": out}} for tool, out in outputs
    ]


# 10. Column names, errors and row counts are not evidence
def test_metadata_is_not_evidence():
    run = {"request": "fix it"}
    events = _events(
        ("run_sql", {"result": {"columns": ["99999"], "rows": [], "row_count": 7}}),
        ("run_sql", {"error": "no such table: 9876543"}),
    )
    ev = grounding_sources(run, [], events)
    check = check_grounding("Revenue was $99,999 or $9,876,543; 7 units.", ev)
    assert set(check["ungrounded"]) == {"$99,999", "$9,876,543", "7"}


# 11. Number formats are read correctly
def test_number_formats():
    assert check_grounding("Margin fell .75%", [])["ungrounded"] == [".75%"]
    assert check_grounding("Revenue was 1.5M", [1.5])["ungrounded"] == ["1.5M"]
    assert check_grounding("Revenue was 1.5M", [1500000])["grounded"]
    assert check_grounding("Stock: 10,20,30", [102030])["numbers_checked"] == 3
    assert check_grounding("Spend USD9876", ["budget USD9876"])["grounded"]


# 12. The [unverified] tag goes exactly on the unbacked number
def test_unverified_tag_lands_in_the_right_place():
    out = mark_unverified("Lost 99 units. Price $99.73", [99.73])
    assert out == "Lost 99 [unverified] units. Price $99.73"
    out = mark_unverified("Hidden on 2026-11-23.", ["2026-11-22T02:10:00Z"])
    assert out == "Hidden on 2026-11-23 [unverified]."


# 14. Diagnosis graders: direction, sentence attribution, whole numbers, cancelled orders
def test_graders_are_not_fooled():
    swapped = "SKU-001 was hidden on Nov 22. SKU-014's price rose from $99 to $139 on Nov 20."
    assert not _hike(_line(swapped, "SKU-001"), 99, 139)
    assert _hike(_line(swapped, "SKU-014"), 99, 139)
    one_sentence = "SKU-001 was hidden on Nov 22 and SKU-014's price rose from $99 to $139."
    assert not _hike(_line(one_sentence, "SKU-001"), 99, 139)
    assert not _hike("SKU-001 fell from $139 to $99", 99, 139)
    assert _hike("price 139.00, up from 99.00", 99, 139)
    assert not _has_num("1,300 units", 300) and _has_num("300 units", 300)
    assert _has_day("On `2026-11-20T06:00:00Z` the bot raised it", 20)  # a full timestamp
    assert _has_day("on Nov 20, the bot", 20) and not _has_day("on 2026-11-200", 20)
    assert not _order_open("SKU-019 is out of stock. RO-002 was cancelled.", "RO-002")
    assert _order_open("SKU-019 is out of stock; RO-002 (300 units) is already open.", "RO-002")


# 17. SQL size caps cover headers and flag every cut
def test_sql_caps_cover_headers_and_flag_cuts():
    box = SqlSandbox({})
    alias = "x" * 25_000
    out = box.run(f'SELECT 1 AS "{alias}"')
    assert out["truncated"] is True and len(json.dumps(out)) < 21_000
    out = box.run(f"SELECT '{'y' * 600}' AS v")
    assert out["truncated"] is True


# 19. An investigation stops at its overall time limit
def test_investigation_stops_at_the_time_limit():
    t = FakeTime()

    class SlowModel(ScriptedModel):
        def complete(self, system, messages, tools):
            t.now += 400  # each turn takes 400 s
            return super().complete(system, messages, tools)

    turns = [[("run_sql", {"sql": "SELECT 1", "purpose": "p"})]] * 5 + [FINAL]
    store = TestClient(create_store(FaultConfig(rate_limit_every=0), clock=t.clock))
    h = Harness(
        SlowModel(turns), RunsDB(":memory:"), store, sleep=t.sleep, clock=t.clock, max_seconds=600
    )
    h.submit = lambda fn, rid: fn(rid)
    with TestClient(__import__("agent.api", fromlist=["create_app"]).create_app(h)) as api:
        run_id = start(api)
        report = api.get(f"/runs/{run_id}/report").json()
    assert "time limit of 600s" in report["diagnosis"]
