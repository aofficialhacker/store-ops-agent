"""The harness: a thin loop of model turns and tool calls, with all state kept in the runs DB.

A run moves:  investigating -> awaiting_review -> executing -> done
                     ^________ reject with comment ________|
Each phase reads its state from the DB and writes it back after every step, so any phase can
be resumed by a fresh process (see `recover`). Supported setup: ONE service process per
database. Each approved write is claimed atomically before it is sent, so it is never sent
twice by two workers; resuming another live process's runs is not supported.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial

import httpx

from agent.analysis import SqlSandbox
from agent.executor import Executor, check_orders, find_tagged_orders, tagged_change
from agent.grounding import check_grounding, grounding_sources, mark_unverified
from agent.models.base import Message, ModelClient
from agent.report import build_report
from agent.runs_db import RunsDB
from agent.store_client import StoreClient
from agent.tools import WRITE_FIELD, ToolContext, dispatch, tool_specs
from agent.trace import Tracer

SYSTEM_PROMPT = """You are a store operations agent for an online store.
The store data covers 2026-11-01 to 2026-11-30 (daily metrics per product).

How to work:
1. Investigate with the tools. Compute every figure with run_sql: never do arithmetic in
   your head and never state a number that is not in a tool or query result. If you want a
   percentage, a ratio, a difference or an average, compute it in SQL first. Write numbers as
   the query returned them (rounding to fewer decimals is fine); no "~" estimates.
   If a query returns an error, fix it and run it again: never skip a check because a query
   failed.
2. Look at both sides of revenue:
   - Demand and catalog: compare each product before and after any change in the change
     history (who changed what, when), and check hidden products.
   - Inventory: for every product compute days of stock left = stock / average daily orders,
     find products that are out of stock (stock 0) or will run out within a week, and read
     the restock orders before proposing any restock (do not re-order what is already open).
3. Propose fixes ONLY with update_price, update_status and create_restock_order. They do not
   run: they are queued for a human to approve. Give a one-sentence reason and the evidence.
   Propose only changes the data supports; "no change needed" is a valid answer.
   If the request names specific changes, propose only those (still checked against the data);
   report any other issue you notice under "Not changed" instead of proposing a fix for it.
4. A deterministic policy checks every write in code. It blocks: a price below unit_cost,
   a price change of more than 30% in one step, a restock order over $5,000 in total, and
   discounting an out-of-stock product. If a proposal comes back blocked, revise it or drop it.
5. When you are done, reply with no tool call and a final summary in markdown:
   ## Findings  (each issue: SKU, what changed and when, the measured impact)
   ## Proposed changes  (proposal id, change, why)
   ## Not changed  (issues you looked at and deliberately left alone, and why)
"""


GROUNDING_REPAIRS = 2
GROUNDING_REPAIR = (
    "Grounding check (automatic): these numbers in your summary do not appear in any tool or "
    "query result: {}. For each one, either run a run_sql query whose result contains it and "
    "quote the value exactly as returned, or delete it from the summary. Writing the same number "
    "with more or fewer digits does not fix it. Then reply with the corrected final summary in "
    "the same format. Do not propose the same changes again; they are already queued."
)


class Harness:
    def __init__(
        self,
        model: ModelClient,
        db: RunsDB,
        store_http: httpx.Client,
        max_steps: int = 25,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        max_seconds: float = 600.0,
    ) -> None:
        self.model = model
        self.db = db
        self.http = store_http
        self.max_steps = max_steps
        self.max_seconds = max_seconds  # overall limit for one investigation phase
        self.sleep = sleep
        self.clock = clock
        self._sandboxes: dict[str, SqlSandbox] = {}
        # Separate workers: slow investigations can never delay already-approved writes.
        self._investigations = ThreadPoolExecutor(max_workers=4, thread_name_prefix="investigate")
        self._executions = ThreadPoolExecutor(max_workers=2, thread_name_prefix="execute")

    def submit(self, fn: Callable[[str], None], run_id: str) -> None:
        is_execute = getattr(fn, "func", fn) == self.execute
        (self._executions if is_execute else self._investigations).submit(fn, run_id)

    def _client(self, tracer: Tracer) -> StoreClient:
        return StoreClient(self.http, sleep=self.sleep, on_retry=tracer.store_retry_hook)

    def start(self, request: str) -> str:
        run_id = self.db.create_run(request)
        Tracer(self.db, run_id).emit("run_started", request=request, model=self.model.name)
        return run_id

    # Phase 1: investigate (and propose)
    def investigate(self, run_id: str) -> None:
        tracer = Tracer(self.db, run_id)
        deadline = self.clock() + self.max_seconds  # the whole phase, snapshot included
        try:
            run = self.db.get_run(run_id)
            client = self._client(tracer)
            if run_id not in self._sandboxes:  # snapshot once per process; rebuilt after restart
                self._sandboxes[run_id] = SqlSandbox.from_store(client)
            ctx = ToolContext(
                run_id, run["round"], client, self._sandboxes[run_id], self.db, tracer
            )
            messages = [Message.from_dict(m) for m in run["messages"]]
            if not messages:
                messages = [Message("user", text=run["request"])]
            text, grounding = self._grounded_summary(ctx, messages, deadline)
            self.db.update_run(
                run_id,
                messages=[m.to_dict() for m in messages],
                diagnosis=text,
                grounding=grounding,
            )
            pending = self.db.proposals(run_id, "pending")
            with self.db.transaction():  # the event and the status it announces, together
                if pending:
                    tracer.emit("awaiting_review", pending=len(pending))
                    self.db.update_run(run_id, status="awaiting_review", stage="awaiting_review")
                else:
                    self.db.update_run(run_id, status="executing", stage="executing")
            if not pending:
                self.submit(self.execute, run_id)  # writes always run on the execution workers
        except Exception as exc:  # noqa: BLE001 - a background run must record any failure
            self.fail(run_id, exc)

    def _grounded_summary(
        self, ctx: ToolContext, messages: list[Message], deadline: float
    ) -> tuple[str, dict]:
        """Run the agent; if its summary has numbers no tool returned, send them back (max 2x).

        Returns the summary and the last grounding check, which the reviewer sees on the run.
        Only the model's words are checked; a harness note (step or time limit) is added after."""
        text, note = self._agent_turns(ctx, messages, deadline)
        for attempt in range(GROUNDING_REPAIRS + 1):
            run = self.db.get_run(ctx.run_id)
            sources = grounding_sources(
                run, self.db.proposals(ctx.run_id), self.db.events(ctx.run_id)
            )
            check = check_grounding(text, sources)
            ctx.tracer.emit("grounding_check", attempt=attempt, **check)
            if check["grounded"] or note or attempt == GROUNDING_REPAIRS:
                break
            messages.append(
                Message("user", text=GROUNDING_REPAIR.format(", ".join(check["ungrounded"])))
            )
            text, note = self._agent_turns(ctx, messages, deadline)
        if not check["grounded"]:  # still unbacked after the repairs: flag them where they stand
            text = mark_unverified(text, sources)
        return (f"{note}\n{text}" if note else text), check

    def _agent_turns(
        self, ctx: ToolContext, messages: list[Message], deadline: float
    ) -> tuple[str, str]:
        """Model turns until a final answer. Returns (the model's text, a harness stop note)."""
        specs = tool_specs()
        for step in range(self.max_steps):
            if self.clock() > deadline:
                return _last_text(
                    messages
                ), f"[Stopped: time limit of {self.max_seconds:.0f}s reached.]"
            with ctx.tracer.timed() as t:
                reply = self.model.complete(SYSTEM_PROMPT, messages, specs)
            msg = reply.message
            ctx.tracer.emit(
                "model_call",
                model=self.model.name,
                step=step,
                text=msg.text,
                tool_calls=[{"name": c.name, "args": c.args} for c in msg.tool_calls],
                input_tokens=reply.usage.input_tokens,
                output_tokens=reply.usage.output_tokens,
                **t,
            )
            messages.append(msg)
            if not msg.tool_calls:
                return msg.text, ""
            for call in msg.tool_calls:
                result = dispatch(ctx, call)
                messages.append(
                    Message("tool", tool_call_id=call.id, tool_name=call.name, result=result)
                )
            self.db.update_run(ctx.run_id, messages=[m.to_dict() for m in messages])
        note = f"[Stopped: step limit of {self.max_steps} reached before a final summary.]"
        return _last_text(messages), note

    # Phase 2: execute approved changes, verify, report
    def execute(self, run_id: str, recovering: bool = False) -> None:
        tracer = Tracer(self.db, run_id)
        try:
            client = self._client(tracer)
            executor = Executor(client, sleep=self.sleep, clock=self.clock)
            approved = [
                p for p in self.db.proposals(run_id) if p["status"] in ("approved", "edited")
            ]
            for p in approved:
                if p["result"]:
                    continue
                try:
                    result = self._run_write(p, client, executor, recovering)
                except Exception as exc:  # noqa: BLE001 - one bad write must not stop the others
                    result = self._error_result(p, exc)
                if result is None:
                    continue  # claimed by another worker, which records its own result
                with self.db.transaction():  # the result and its trace event, together
                    self.db.update_proposal(p["id"], result=result)
                    tracer.emit("write_result", proposal_id=p["id"], **result)
            approved_ids = {p["id"] for p in approved}
            fresh = [q for q in self.db.proposals(run_id) if q["id"] in approved_ids]
            if all(q["result"] for q in fresh):  # else the worker that claimed a write finishes
                self.finish(run_id)
        except Exception as exc:  # noqa: BLE001 - a background run must record any failure
            self.fail(run_id, exc)

    def _run_write(
        self, p: dict, client: StoreClient, executor: Executor, recovering: bool
    ) -> dict | None:
        args = p["final_args"] or p["args"]
        if p["started_at"]:  # started earlier and never finished
            if not recovering:
                return None
            found = self._reconcile_after_restart(client, p, args)
            if found is not None:
                return found
        else:
            baseline = None
            if p["tool"] != "create_restock_order":  # remember the value before we touch it
                field = WRITE_FIELD[p["tool"]]
                baseline = {"value": client.get_product(args["product_id"])[field]}
            if not self.db.claim_write(p["id"], baseline):
                return None
        tagged = {**args, "reason": f"[{p['id']}] {p['reason']}"}
        return asdict(executor.execute(p["tool"], tagged))

    def _error_result(self, p: dict, exc: Exception) -> dict:
        fresh = next(q for q in self.db.proposals(p["run_id"]) if q["id"] == p["id"])
        if fresh["started_at"]:  # claimed, so the write may have gone out
            return _result(p, "unknown", f"could not finish or check this write ({exc})")
        return _result(
            p, "failed", f"could not read the product before writing ({exc}); nothing was sent"
        )

    def _reconcile_after_restart(self, client: StoreClient, p: dict, args: dict) -> dict | None:
        """A write was started before a crash. Find out what happened from the store itself.

        Never re-orders stock, never resends a status change (it may still be propagating),
        and never re-applies a price over a change made since: a price is resent only when the
        store still shows exactly the value seen just before the write. Returns a result, or
        None when that resend is safe (it then goes through the normal checks)."""
        pid, field, tag = args["product_id"], WRITE_FIELD[p["tool"]], f"[{p['id']}]"
        if p["tool"] == "create_restock_order":
            outcome, detail, order = check_orders(
                find_tagged_orders(client, pid, tag), int(args["quantity"])
            )
            if outcome == "unknown":
                detail = (
                    f"a restart interrupted this order and {detail}; it was NOT resent. "
                    f"Check the restock orders for '{tag}' before ordering again"
                )
            return _result(p, outcome, detail, order)
        product = client.get_product(pid)
        applied = tagged_change(client, pid, field, tag)
        have, want = product[field], args[field]
        if field == "price":
            have, want = round(float(have), 2), round(float(want), 2)
        if have == want:
            who = f"this write ({applied['id']})" if applied else "the store (author unconfirmed)"
            return _result(p, "succeeded", f"{field} reads {product[field]}, set by {who}", product)
        if applied is not None:
            detail = (
                f"applied before the restart ({applied['id']}), but {field} has since changed to "
                f"{product[field]}; not re-applied, so a later change is not overwritten"
            )
            return _result(p, "failed", detail, product)
        if field == "status":
            detail = (
                f"a restart interrupted this status change; it is not visible yet and may still "
                f"be propagating, so it was NOT resent. Check {pid} before changing it again"
            )
            return _result(p, "unknown", detail, product)
        base = (p.get("baseline") or {}).get("value")
        if base is None or round(float(base), 2) != have:
            detail = (
                f"price is {have:.2f}, not the {base} seen just before the write; someone changed "
                "it, so it was NOT re-applied"
            )
            return _result(p, "failed", detail, product)
        return None

    def finish(self, run_id: str) -> None:
        run = self.db.get_run(run_id)
        report = build_report(run, self.db.proposals(run_id), self.db.events(run_id))
        with self.db.transaction():
            Tracer(self.db, run_id).emit("run_finished", overall_status=report["overall_status"])
            self.db.update_run(run_id, status="completed", stage="done", report=report)
        self._sandboxes.pop(run_id, None)

    def fail(self, run_id: str, exc: BaseException) -> None:
        error = f"{type(exc).__name__}: {exc}"
        run = {**self.db.get_run(run_id), "error": error}  # the report sees the error
        report = build_report(run, self.db.proposals(run_id), self.db.events(run_id))
        with self.db.transaction():  # error, report, terminal status and event: all or nothing
            Tracer(self.db, run_id).emit("error", error=error)
            self.db.update_run(run_id, error=error, status="failed", stage="done", report=report)
        self._sandboxes.pop(run_id, None)

    def recover(self) -> list[str]:
        """Resume runs a previous process left mid-phase. Paused runs need nothing."""
        # Read both lists before submitting anything: a resumed investigation could otherwise
        # reach "executing" and be picked up a second time by the second scan.
        investigating = self.db.runs_with_status("running")
        executing = self.db.runs_with_status("executing")
        for run_id in investigating:
            self.submit(self.investigate, run_id)
        for run_id in executing:
            self.submit(partial(self.execute, recovering=True), run_id)
        return investigating + executing


def _last_text(messages: list[Message]) -> str:
    return next((m.text for m in reversed(messages) if m.role == "assistant" and m.text), "")


def _result(p: dict, outcome: str, detail: str, readback: dict | None = None) -> dict:
    """A write result decided by the harness (after a restart or an error), not by a send."""
    return {
        "tool": p["tool"],
        "args": p["final_args"] or p["args"],
        "outcome": outcome,
        "detail": detail,
        "readback": readback,
        "attempts": 0,
        "http_sends": 0,
        "lost_responses": 0,
        "steps": ["decided by the harness"],
    }
