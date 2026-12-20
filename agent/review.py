"""Human review of proposed changes: approve, edit (re-checked by the policy), or reject.

The request is strict (unknown fields, duplicate decisions or a value on a non-edit are
refused) and validated as a whole before anything is recorded: if one edit is blocked by the
policy, nothing is applied (HTTP 422). Recording happens in ONE transaction that first checks
every decided proposal is still pending, so two reviewers cannot overwrite each other, and the
next phase is saved together with the decisions, so a crash cannot leave a half-saved review.
"""

from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
)

from agent.models.base import Message
from agent.policy import ProductFacts, decide
from agent.runs_db import RunsDB
from agent.store_client import StoreClient, StoreError
from agent.tools import TOOLS, WRITE_FIELD
from agent.trace import Tracer

Next = Literal["wait", "investigate", "execute"]


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: str
    action: Literal["approve", "edit", "reject"]
    # The new price / status / quantity, for "edit" only. Strict types: true/false is not a number.
    value: StrictInt | StrictFloat | StrictStr | None = None
    comment: str = ""


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[ReviewDecision] = []
    approve_all: StrictBool = False  # approve every pending proposal not named in `decisions`
    # The review round the reviewer looked at (GET /runs/{id} shows it). Required with
    # approve_all, so a click on round 1 can never approve proposals made in round 2.
    round: StrictInt | None = None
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


def _check_decision(d: ReviewDecision, pending: dict[str, dict]) -> dict:
    p = pending.get(d.proposal_id)
    if p is None:
        raise ReviewError(422, f"{d.proposal_id} is not a pending proposal of this run")
    if d.action == "reject" and not d.comment.strip():
        raise ReviewError(422, f"{d.proposal_id}: a rejection needs a comment for the agent")
    if d.action == "edit" and d.value is None:
        raise ReviewError(422, f"{d.proposal_id}: an edit needs a value")
    if d.action != "edit" and "value" in d.model_fields_set:  # even an explicit null
        raise ReviewError(422, f"{d.proposal_id}: a value is only allowed with action 'edit'")
    return p


def _validate(req: ReviewRequest, pending: dict[str, dict], client: StoreClient) -> list[tuple]:
    ids = [d.proposal_id for d in req.decisions]
    if len(ids) != len(set(ids)):
        raise ReviewError(422, "each proposal may appear only once in a review")
    decisions = list(req.decisions)
    if req.approve_all:
        decisions += [
            ReviewDecision(proposal_id=pid, action="approve") for pid in pending if pid not in ids
        ]
    if not decisions:
        raise ReviewError(422, "no decisions given")
    planned = []
    for d in decisions:
        p = _check_decision(d, pending)
        new_args = _edited_args(p, d.value, client) if d.action == "edit" else None
        planned.append((d, p, new_args))
    return planned


def apply_review(db: RunsDB, client: StoreClient, run_id: str, req: ReviewRequest) -> Next:
    run = db.get_run(run_id)
    if run is None:
        raise ReviewError(404, "run not found")
    if run["status"] != "awaiting_review":
        raise ReviewError(409, f"run is {run['status']}, not awaiting_review")
    if req.approve_all and req.round is None:
        raise ReviewError(422, 'approve_all needs the review round you looked at, e.g. "round": 1')
    if req.round is not None and req.round != run["round"]:
        raise ReviewError(
            409, f"you reviewed round {req.round}, the run is now at round {run['round']}"
        )
    pending = {p["id"]: p for p in db.proposals(run_id, "pending")}
    planned = _validate(req, pending, client)  # may read the store; done outside the transaction

    with db.transaction():
        run = db.get_run(run_id)
        still_pending = {p["id"] for p in db.proposals(run_id, "pending")}
        stale_round = req.round is not None and req.round != run["round"]
        if (
            run["status"] != "awaiting_review"
            or stale_round
            or any(p["id"] not in still_pending for _, p, _ in planned)
        ):
            raise ReviewError(409, "this run was reviewed by another request; reload and retry")
        _record(db, run_id, req.reviewer, planned)
        return _next_phase(db, run)


def _record(db: RunsDB, run_id: str, reviewer: str, planned: list[tuple]) -> None:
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
            reviewer=reviewer,
            original=p["args"],
            final=new_args or p["args"],
            comment=d.comment,
        )


def _next_phase(db: RunsDB, run: dict) -> Next:
    run_id = run["id"]
    if db.proposals(run_id, "pending"):
        return "wait"
    this_round = [p for p in db.proposals(run_id) if p["round"] == run["round"]]
    if not any(p["status"] == "rejected" for p in this_round):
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
