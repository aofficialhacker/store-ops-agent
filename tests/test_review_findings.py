"""Regression tests: each one reproduces a reviewer finding and proves the fix."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient
from test_harness import FINAL, SQL, FakeTime, W, make, start

from agent import review as review_mod
from agent.analysis import SqlSandbox
from agent.executor import Executor
from agent.grounding import check_grounding
from agent.loop import Harness
from agent.models.base import ToolCall
from agent.policy import ProductFacts, decide
from agent.report import build_report
from agent.runs_db import RunsDB
from agent.store_client import StoreClient, StoreError
from agent.tools import ToolContext, dispatch
from agent.trace import Tracer
from store_api.app import create_app as create_store
from store_api.models import FaultConfig

TWO = [[W("update_price", "SKU-001", price=99.0), W("update_status", "SKU-014", status="active")]]


def paused(turns=None):
    api, store, _ = make([*(turns or TWO), FINAL])
    api.__enter__()
    run_id = start(api)
    pend = {p["tool"]: p["id"] for p in api.get(f"/runs/{run_id}").json()["pending_proposals"]}
    return api, store, run_id, pend


# 1. A stale review cannot overwrite a decision recorded in between
def test_stale_review_is_refused(monkeypatch):
    api, _, run_id, pend = paused()
    db = api.app.state.harness.db
    original = review_mod._validate

    def validate_then_someone_else_rejects(req, pending, client):
        planned = original(req, pending, client)
        db.update_proposal(pend["update_price"], status="rejected", comment="no")
        return planned

    monkeypatch.setattr(review_mod, "_validate", validate_then_someone_else_rejects)
    resp = api.post(f"/runs/{run_id}/review", json={"approve_all": True, "round": 1})
    assert resp.status_code == 409
    assert db.proposals(run_id, "pending")[0]["id"] == pend["update_status"]  # nothing recorded


# 4 + 12. Strict review requests
@pytest.mark.parametrize(
    "body",
    [
        {
            "approve_all": True,
            "round": 1,
            "decision": [{"proposal_id": "x", "action": "reject"}],
        },  # typo
        {"approve_all": "yes", "round": 1},  # not a real boolean
    ],
)
def test_malformed_review_is_refused(body):
    api, _, run_id, _ = paused()
    assert api.post(f"/runs/{run_id}/review", json=body).status_code == 422
    assert len(api.get(f"/runs/{run_id}").json()["pending_proposals"]) == 2


def test_duplicate_and_misplaced_values_are_refused():
    api, _, run_id, pend = paused()
    pid = pend["update_price"]
    dup = {
        "decisions": [
            {"proposal_id": pid, "action": "reject", "comment": "no"},
            {"proposal_id": pid, "action": "approve"},
        ]
    }
    assert api.post(f"/runs/{run_id}/review", json=dup).status_code == 422
    value_on_approve = {"decisions": [{"proposal_id": pid, "action": "approve", "value": 10}]}
    assert api.post(f"/runs/{run_id}/review", json=value_on_approve).status_code == 422


# 6. A crash while saving a review leaves nothing half-saved
def test_review_is_all_or_nothing(monkeypatch):
    api, _, run_id, _ = paused()
    db = api.app.state.harness.db

    def crash(_db, _run):
        raise RuntimeError("process died")

    monkeypatch.setattr(review_mod, "_next_phase", crash)
    with pytest.raises(RuntimeError):
        api.post(f"/runs/{run_id}/review", json={"approve_all": True, "round": 1})
    assert len(db.proposals(run_id, "pending")) == 2
    assert db.get_run(run_id)["status"] == "awaiting_review"


# 10 + 11. Prices must be finite and in whole cents, at review and at dispatch
@pytest.mark.parametrize("value", ["NaN", "inf", 99.004])
def test_bad_prices_are_refused_on_edit(value):
    api, _, run_id, pend = paused()
    body = {"decisions": [{"proposal_id": pend["update_price"], "action": "edit", "value": value}]}
    assert api.post(f"/runs/{run_id}/review", json=body).status_code == 422


def test_policy_blocks_nan_and_fractional_cents_on_its_own():
    p = ProductFacts("SKU-001", 139.0, 42.0, 310, "active", 500)
    assert decide("update_price", "write", {"price": math.nan}, p).verdict == "block"
    assert decide("update_price", "write", {"price": 99.004}, p).verdict == "block"


def _ctx():
    t = FakeTime()
    store = StoreClient(
        TestClient(create_store(FaultConfig(rate_limit_every=0), clock=t.clock)), sleep=t.sleep
    )
    db = RunsDB(":memory:")
    run_id = db.create_run("x")
    return ToolContext(run_id, 1, store, SqlSandbox({}), db, Tracer(db, run_id)), db, run_id


# 9 + 16 + 19. Canonical ids, required reasons, every attempt traced
def test_dispatch_refuses_encoded_ids_and_empty_reasons_and_traces_them():
    ctx, db, run_id = _ctx()
    encoded = ToolCall(
        "c1",
        "update_price",
        {"product_id": "SKU-%30%30%31", "price": 99.0, "reason": "fix it", "evidence": "the query"},
    )
    empty = ToolCall(
        "c2",
        "update_price",
        {"product_id": "SKU-001", "price": 99.0, "reason": " ", "evidence": ""},
    )
    unknown = ToolCall("c3", "delete_everything", {})
    for call in (encoded, empty, unknown):
        assert "error" in dispatch(ctx, call)
    assert db.proposals(run_id) == []
    traced = [e["payload"]["tool"] for e in db.events(run_id) if e["type"] == "tool_call"]
    assert traced == ["update_price", "update_price", "delete_everything"]


class FlakyClient(StoreClient):
    """Simulates the problems the reviewer described, on top of the real mock store."""

    def __init__(self, http, mode, **kw):
        super().__init__(http, **kw)
        self.mode = mode
        self.calls = 0

    def set_price(self, product_id, price, reason, before_retry=None):
        self.calls += 1
        out = super().set_price(product_id, price, reason, before_retry)
        if self.mode == "someone_else" and self.calls == 1:  # after the silent first drop
            super().set_price(product_id, 160.0, "colleague")
        return out

    def create_restock(self, product_id, quantity, reason, before_retry=None):
        if self.mode == "timeout_after_create":
            super().create_restock(product_id, quantity, reason)
            raise StoreError(0, "ReadTimeout (write outcome unknown)")
        if self.mode == "timeout_before_create":
            raise StoreError(0, "ConnectTimeout (write outcome unknown)")
        return super().create_restock(product_id, quantity, reason, before_retry)


def _executor(mode, silent="first_write"):
    t = FakeTime()
    app = create_store(
        FaultConfig(rate_limit_every=0, silent_price_fail_mode=silent, status_lag_seconds=0),
        clock=t.clock,
    )
    client = FlakyClient(TestClient(app), mode, sleep=t.sleep)
    return Executor(client, sleep=t.sleep, clock=t.clock), client


# 2. A retry never pushes a price that someone else moved meanwhile
def test_price_retry_stops_when_someone_else_changed_the_price():
    ex, client = _executor("someone_else")
    r = ex.execute("update_price", {"product_id": "SKU-001", "price": 99.0, "reason": "[P-1] x"})
    assert r.outcome == "failed"
    assert "changed by someone else to 160.00" in r.detail
    assert client.get_product("SKU-001")["price"] == 160.0


# 5. A lost response is settled by reading the store, and an order is never sent twice
def test_lost_order_response_is_settled_by_its_tag():
    ex, client = _executor("timeout_after_create")
    r = ex.execute(
        "create_restock_order",
        {"product_id": "SKU-008", "quantity": 150, "reason": "[P-abc] restock"},
    )
    assert r.outcome == "succeeded"
    assert len(client.restock_orders(product_id="SKU-008", status="open")) == 1


def test_order_that_may_not_exist_is_unknown_not_resent():
    ex, client = _executor("timeout_before_create")
    r = ex.execute(
        "create_restock_order",
        {"product_id": "SKU-008", "quantity": 150, "reason": "[P-abc] restock"},
    )
    assert r.outcome == "unknown"
    assert "NOT resent" in r.detail
    assert client.restock_orders(product_id="SKU-008", status="open") == []


def _recovering_harness(order_qty):
    """A run left in 'executing' with a restock that was started but never recorded."""
    t = FakeTime()
    store_http = TestClient(create_store(FaultConfig(rate_limit_every=0), clock=t.clock))
    db = RunsDB(":memory:")
    run_id = db.create_run("x")
    pid = db.add_proposal(
        run_id,
        1,
        "create_restock_order",
        {"product_id": "SKU-008", "quantity": 150},
        reason="restock",
        evidence="the query",
    )
    db.update_proposal(pid, status="approved")
    assert db.claim_write(pid)
    if order_qty:
        StoreClient(store_http).create_restock("SKU-008", order_qty, f"[{pid}] restock")
    db.update_run(run_id, status="executing", stage="executing")
    h = Harness(None, db, store_http, sleep=t.sleep, clock=t.clock)  # model unused here
    h.submit = lambda fn, rid: fn(rid)
    h.recover()
    return db, run_id, StoreClient(store_http)


# 3. After a restart, a started order that cannot be found is reported unknown, not resent
def test_restart_never_resends_an_order():
    db, run_id, store = _recovering_harness(order_qty=0)
    report = db.get_run(run_id)["report"]
    assert report["changes"][0]["outcome"] == "unknown"
    assert report["overall_status"] == "failed"
    assert "OUTCOME UNKNOWN" in report["summary"]
    assert store.restock_orders(product_id="SKU-008", status="open") == []


# 7. After a restart, a tagged order with the wrong quantity is not "success"
def test_restart_checks_the_order_quantity():
    db, run_id, _ = _recovering_harness(order_qty=1)
    report = db.get_run(run_id)["report"]
    assert report["changes"][0]["outcome"] == "failed"
    assert report["overall_status"] == "failed"


# 8. Only one worker can ever claim a write
def test_a_write_can_be_claimed_once():
    db = RunsDB(":memory:")
    run_id = db.create_run("x")
    pid = db.add_proposal(run_id, 1, "update_price", {"product_id": "SKU-001", "price": 99.0})
    assert db.claim_write(pid) is True
    assert db.claim_write(pid) is False


# 14 + 15. Grounding: ids are not data, ranges and dates are checked
def test_numbers_inside_ids_do_not_ground_a_claim():
    assert check_grounding("Cut it to $19.00", ['{"id": "SKU-019"}'])["ungrounded"] == ["$19.00"]


def test_both_ends_of_a_range_and_dates_are_checked():
    check = check_grounding("Orders 30-98765 units since 2026-11-21.", ['{"orders": 30}'])
    assert set(check["ungrounded"]) == {"98765", "2026-11-21"}
    ok = check_grounding(
        "Hidden on 2026-11-22 (Nov 22).", ['{"timestamp": "2026-11-22T02:10:00Z"}']
    )
    assert ok["grounded"] is True


# 16. Unsupported numbers are shouted in the summary
def test_ungrounded_diagnosis_puts_a_warning_in_the_summary():
    run = {"id": "r", "request": "x", "diagnosis": "Revenue fell 37.5%.", "error": None}
    report = build_report(run, [], [])
    assert "WARNING" in report["summary"] and "37.5%" in report["summary"]


# 22. One huge row cannot flood the prompt
def test_group_concat_result_is_capped():
    box = SqlSandbox(
        {
            "daily_metrics": [
                {
                    "revenue": 1234.56,
                    "date": "d",
                    "product_id": "p",
                    "page_views": 1,
                    "add_to_carts": 1,
                    "orders": 1,
                }
            ]
            * 600
        }
    )
    out = box.run("SELECT group_concat(revenue) AS all_rev FROM daily_metrics")
    assert len(out["rows"][0][0]) < 600
    assert "[cut," in out["rows"][0][0]


def test_grounded_summary_still_passes_end_to_end():
    with make([[SQL], FINAL])[0] as api:
        run_id = start(api)
        assert api.get(f"/runs/{run_id}/report").json()["grounding"]["grounded"] is True
