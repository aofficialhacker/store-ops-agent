"""Human review of proposed changes: approve, edit (re-checked by the policy), or reject.

The whole review request is validated before anything is recorded: if one edit is blocked by
the policy, nothing in the request is applied and the reviewer gets the reasons (HTTP 422).
Rejections send the run back to the model with the comments; otherwise approved changes run.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ValidationError

from agent.models.base import Message
from agent.policy import ProductFacts, decide
from agent.runs_db import RunsDB
from agent.store_client import StoreClient, StoreError
from agent.tools import TOOLS, WRITE_FIELD
from agent.trace import Tracer

Next = Literal["wait", "investigate", "execute"]


class ReviewDecision(BaseModel):
    proposal_id: str
    action: Literal["approve", "edit", "reject"]
    value: float | int | str | None = None  # the new price / status / quantity, for "edit"
    comment: str = ""


class ReviewRequest(BaseModel):
    decisions: list[ReviewDecision] = []
    approve_all: bool = False  # approve every pending proposal not named in `decisions`
    reviewer: str = "reviewer"


class ReviewError(Exception):
    def __init__(self, status_code: int, detail: object) -> None:
        super().__init__(str(detail))
        self.status_code = status_code
        self.detail = detail


def _edited_args(p: dict, value: object, client: StoreClient) -> dict:
    tool, field = p["tool"], WRITE_FIELD[p["tool"]]
    candidate = {**p["args"], field: value, "reason": p["reason"], "evidence": p["evidence"]}
    try:
        typed = TOOLS[tool].input_model.model_validate(candidate)
    except ValidationError as exc:
        raise ReviewError(
            422, f"{p['id']}: invalid value: {exc.errors(include_url=False)}"
        ) from exc
    new_args = {"product_id": p["args"]["product_id"], field: getattr(typed, field)}
    try:
        product = ProductFacts.from_api(client.get_product(new_args["product_id"]))
    except StoreError as exc:
        raise ReviewError(502, f"could not read product to re-check policy: {exc}") from exc
    decision = decide(tool, "write", new_args, product)
    if decision.verdict == "block":
        raise ReviewError(
            422, {"proposal_id": p["id"], "blocked_by_policy": list(decision.reasons)}
        )
    return new_args


def _validate(req: ReviewRequest, pending: dict[str, dict], client: StoreClient) -> list[tuple]:
    named = {d.proposal_id for d in req.decisions}
    decisions = list(req.decisions)
    if req.approve_all:
        decisions += [
            ReviewDecision(proposal_id=pid, action="approve") for pid in pending if pid not in named
        ]
    if not decisions:
        raise ReviewError(422, "no decisions given")
    planned = []
    for d in decisions:
        p = pending.get(d.proposal_id)
        if p is None:
            raise ReviewError(422, f"{d.proposal_id} is not a pending proposal of this run")
        if d.action == "reject" and not d.comment.strip():
            raise ReviewError(422, f"{d.proposal_id}: a rejection needs a comment for the agent")
        if d.action == "edit" and d.value is None:
            raise ReviewError(422, f"{d.proposal_id}: an edit needs a value")
        new_args = _edited_args(p, d.value, client) if d.action == "edit" else None
        planned.append((d, p, new_args))
    return planned


def apply_review(db: RunsDB, client: StoreClient, run_id: str, req: ReviewRequest) -> Next:
    run = db.get_run(run_id)
    if run is None:
        raise ReviewError(404, "run not found")
    if run["status"] != "awaiting_review":
        raise ReviewError(409, f"run is {run['status']}, not awaiting_review")
    pending = {p["id"]: p for p in db.proposals(run_id, "pending")}
    planned = _validate(req, pending, client)
    if not db.claim(run_id, "awaiting_review", "reviewing", "reviewing"):
        raise ReviewError(409, "run was reviewed by another request")

    tracer = Tracer(db, run_id)
    status_for = {"approve": "approved", "edit": "edited", "reject": "rejected"}
    for d, p, new_args in planned:
        db.update_proposal(
            p["id"], status=status_for[d.action], final_args=new_args, comment=d.comment
        )
        tracer.emit(
            "review_decision",
            proposal_id=p["id"],
            action=d.action,
            reviewer=req.reviewer,
            original=p["args"],
            final=new_args or p["args"],
            comment=d.comment,
        )

    if db.proposals(run_id, "pending"):
        db.update_run(run_id, status="awaiting_review", stage="awaiting_review")
        return "wait"
    this_round = [p for p in db.proposals(run_id) if p["round"] == run["round"]]
    rejected = [p for p in this_round if p["status"] == "rejected"]
    if not rejected:
        db.update_run(run_id, status="executing", stage="executing")
        return "execute"
    lines = [_review_line(p) for p in this_round if p["status"] != "superseded"]
    note = (
        "Reviewer decisions on your proposals:\n" + "\n".join(lines) + "\n\n"
        "Revise your plan for the rejected changes: propose an alternative with the write tools, "
        "or explain why no change is needed. Do not propose the approved changes again. "
        "End with an updated final summary in the same format."
    )
    messages = [*run["messages"], Message("user", text=note).to_dict()]
    db.update_run(
        run_id, messages=messages, round=run["round"] + 1, status="running", stage="investigating"
    )
    return "investigate"


def _review_line(p: dict) -> str:
    args = p["final_args"] or p["args"]
    change = f"{p['tool']} {args}"
    if p["status"] == "rejected":
        return f"- {p['id']} {change}: REJECTED. Reviewer comment: {p['comment']}"
    return f"- {p['id']} {change}: {p['status']} (will be applied)"
