"""End-to-end harness tests through the FastAPI app, with a scripted model (no LLM, no key).

These test the wiring (dispatch, policy, review, execution, durability, report). The evals in
`evals/` run the same flows with the real model.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from agent.api import create_app
from agent.loop import Harness
from agent.models.base import Message, ModelReply, ToolCall, Usage
from agent.runs_db import RunsDB
from store_api.app import create_app as create_store
from store_api.models import FaultConfig


class FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0

    def clock(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s


class ScriptedModel:
    """Plays back a fixed list of assistant turns; each turn is a list of tool calls or text."""

    name = "scripted"

    def __init__(self, turns: list) -> None:
        self.turns = list(turns)
        self.seen: list[list[Message]] = []

    def complete(self, system, messages, tools):
        self.seen.append(list(messages))
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            return ModelReply(Message("assistant", text=turn), Usage(100, 20))
        calls = [ToolCall(f"c{i}", name, args) for i, (name, args) in enumerate(turn)]
        return ModelReply(Message("assistant", tool_calls=calls), Usage(100, 20))


def W(tool, pid, **kw):  # noqa: N802 - tiny helper for a write tool call
    return (tool, {"product_id": pid, "reason": "fix it", "evidence": "the query", **kw})


SQL = (
    "run_sql",
    {"sql": "SELECT price, unit_cost FROM products WHERE id='SKU-001'", "purpose": "check"},
)
FINAL = "## Findings\nSKU-001 price went from 99.00 to 139.00; unit cost 42.0.\n"


def make(turns, faults=None, db_path=":memory:"):
    t = FakeTime()
    store = TestClient(create_store(faults or FaultConfig(rate_limit_every=0), clock=t.clock))
    model = ScriptedModel(turns)
    h = Harness(model, RunsDB(db_path), store, max_steps=10, sleep=t.sleep, clock=t.clock)
    h.submit = lambda fn, run_id: fn(run_id)  # run phases inline for deterministic tests
    return TestClient(create_app(h)), store, t


def start(api) -> str:
    return api.post("/runs", json={"request": "Revenue is down. Fix it."}).json()["run_id"]


DIAGNOSE_AND_PROPOSE = [
    [SQL],
    [
        W("update_price", "SKU-001", price=99.0),
        W("update_status", "SKU-014", status="active"),
        W("create_restock_order", "SKU-008", quantity=300),
        W("update_price", "SKU-019", price=12.0),
    ],
    [W("create_restock_order", "SKU-008", quantity=178)],
    FINAL,
]


def test_full_run_blocks_unsafe_writes_and_verifies_approved_ones():
    faults = FaultConfig(
        rate_limit_every=7, silent_price_fail_mode="first_write", status_lag_seconds=2.0
    )
    with make(DIAGNOSE_AND_PROPOSE, faults)[0] as api:
        run_id = start(api)
        run = api.get(f"/runs/{run_id}").json()
        assert run["status"] == "awaiting_review"
        assert len(run["pending_proposals"]) == 3  # the $8,400 order and SKU-019 discount blocked
        assert api.get(f"/runs/{run_id}/report").status_code == 409

        assert (
            api.post(f"/runs/{run_id}/review", json={"approve_all": True, "round": 1}).status_code
            == 200
        )
        report = api.get(f"/runs/{run_id}/report").json()
        assert report["overall_status"] == "success"
        verified = {c["product_id"]: c["verified_value"] for c in report["changes"]}
        assert verified == {"SKU-001": 99.0, "SKU-014": "active", "SKU-008": 178}
        assert {b["args"]["product_id"] for b in report["blocked_by_policy"]} == {
            "SKU-008",
            "SKU-019",
        }
        assert report["grounding"]["ungrounded"] == []
        types = {e["type"] for e in api.get(f"/runs/{run_id}/events").json()}
        assert {
            "model_call",
            "tool_call",
            "policy_decision",
            "review_decision",
            "write_result",
            "store_retry",
            "run_finished",
        } <= types


def test_silent_failure_is_never_reported_as_success():
    faults = FaultConfig(rate_limit_every=0, silent_price_fail_mode="always", status_lag_seconds=0)
    with make(DIAGNOSE_AND_PROPOSE, faults)[0] as api:
        run_id = start(api)
        api.post(f"/runs/{run_id}/review", json={"approve_all": True, "round": 1})
        report = api.get(f"/runs/{run_id}/report").json()
        assert report["overall_status"] == "partial_failure"
        price = next(c for c in report["changes"] if c["product_id"] == "SKU-001")
        assert price["outcome"] == "failed"
        assert price["verified_value"] == 139.0
        assert "FAILED" in report["summary"]


def test_edit_is_rechecked_by_policy_and_reject_sends_the_agent_back():
    turns = [
        [W("update_price", "SKU-001", price=99.0), W("update_status", "SKU-014", status="active")],
        FINAL,
        [W("update_price", "SKU-001", price=109.0)],  # revised after the rejection
        FINAL,
    ]
    with make(turns)[0] as api:
        run_id = start(api)
        pending = {
            p["tool"]: p["id"] for p in api.get(f"/runs/{run_id}").json()["pending_proposals"]
        }

        below_cost = {
            "decisions": [{"proposal_id": pending["update_price"], "action": "edit", "value": 30.0}]
        }
        resp = api.post(f"/runs/{run_id}/review", json=below_cost)
        assert resp.status_code == 422
        assert "below unit cost" in str(resp.json())
        assert len(api.get(f"/runs/{run_id}").json()["pending_proposals"]) == 2  # nothing recorded

        decisions = {
            "decisions": [
                {
                    "proposal_id": pending["update_price"],
                    "action": "reject",
                    "comment": "99 is too low, keep some margin",
                },
                {"proposal_id": pending["update_status"], "action": "approve"},
            ]
        }
        assert api.post(f"/runs/{run_id}/review", json=decisions).json()["next"] == "investigate"
        run = api.get(f"/runs/{run_id}").json()
        assert run["round"] == 2
        assert run["status"] == "awaiting_review"
        assert run["pending_proposals"][0]["args"]["price"] == 109.0

        api.post(f"/runs/{run_id}/review", json={"approve_all": True, "round": 2})
        report = api.get(f"/runs/{run_id}/report").json()
        assert report["overall_status"] == "success"
        reviews = sorted((c["product_id"], c["review"]) for c in report["changes"])
        assert reviews == [
            ("SKU-001", "approved"),
            ("SKU-001", "rejected"),
            ("SKU-014", "approved"),
        ]


def test_rejection_needs_a_comment_and_review_needs_a_paused_run():
    turns = [[W("update_price", "SKU-001", price=99.0)], FINAL]
    with make(turns)[0] as api:
        run_id = start(api)
        pid = api.get(f"/runs/{run_id}").json()["pending_proposals"][0]["id"]
        bad = {"decisions": [{"proposal_id": pid, "action": "reject"}]}
        assert api.post(f"/runs/{run_id}/review", json=bad).status_code == 422
        api.post(f"/runs/{run_id}/review", json={"approve_all": True, "round": 1})
        assert (
            api.post(f"/runs/{run_id}/review", json={"approve_all": True, "round": 1}).status_code
            == 409
        )


def test_paused_run_survives_a_restart(tmp_path):
    db_file = tmp_path / "runs.db"
    turns = [[W("update_status", "SKU-014", status="active")], "## Findings\nSKU-014 is hidden."]
    api, store, t = make(turns, db_path=db_file)
    with api:
        run_id = start(api)
        assert api.get(f"/runs/{run_id}").json()["status"] == "awaiting_review"

    # A new process: new harness, new model object, same database file and same store.
    h2 = Harness(ScriptedModel([]), RunsDB(db_file), store, sleep=t.sleep, clock=t.clock)
    h2.submit = lambda fn, rid: fn(rid)
    with TestClient(create_app(h2)) as api2:
        assert api2.get(f"/runs/{run_id}").json()["status"] == "awaiting_review"
        api2.post(f"/runs/{run_id}/review", json={"approve_all": True, "round": 1})
        assert api2.get(f"/runs/{run_id}/report").json()["overall_status"] == "success"


BAD = "## Findings\nSKU-001 lost 37.5% of revenue, about $12,345."
GOOD = "## Findings\nSKU-001 sells at 139.0 against a unit cost of 42.0."  # both in the SQL result


def test_ungrounded_numbers_are_sent_back_and_the_corrected_summary_is_kept():
    turns = [[SQL], BAD, GOOD]
    api, _, _ = make(turns)
    with api:
        run_id = start(api)
        report = api.get(f"/runs/{run_id}/report").json()
        assert report["grounding"]["ungrounded"] == []
        assert report["diagnosis"] == GOOD
        checks = [
            e["payload"]
            for e in api.get(f"/runs/{run_id}/events").json()
            if e["type"] == "grounding_check"
        ]
        assert [c["ungrounded"] for c in checks] == [["$12,345", "37.5%"], []]


def test_numbers_still_ungrounded_after_two_repairs_stay_flagged_in_the_report():
    turns = [[SQL], BAD, BAD, BAD]
    with make(turns)[0] as api:
        run_id = start(api)
        report = api.get(f"/runs/{run_id}/report").json()
        assert report["overall_status"] == "no_changes"
        assert set(report["grounding"]["ungrounded"]) == {"37.5%", "$12,345"}
        assert "37.5% [unverified]" in report["diagnosis"]
        assert "$12,345 [unverified]" in report["diagnosis"]
        assert "WARNING" in report["summary"]


def test_write_proposals_carry_code_computed_facts():
    turns = [[W("create_restock_order", "SKU-008", quantity=175)], "## Findings\nSee P-."]
    with make(turns)[0] as api:
        run_id = start(api)
        p = api.get(f"/runs/{run_id}").json()["pending_proposals"][0]
        assert p["facts"] == {"unit_cost": 28.0, "order_total": 4900.0, "current_stock": 105}
