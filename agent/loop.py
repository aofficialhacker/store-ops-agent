"""The harness: a thin loop of model turns and tool calls, with all state kept in the runs DB.

A run moves:  investigating -> awaiting_review -> (reviewing) -> executing -> done
                     ^______________ reject with comment ______________|
Each phase reads its state from the DB and writes it back after every step, so any phase can
be resumed by a fresh process (see `recover`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import httpx

from agent.analysis import SqlSandbox
from agent.executor import Executor
from agent.models.base import Message, ModelClient
from agent.report import build_report, check_grounding, grounding_sources
from agent.runs_db import RunsDB, now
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
2. Look at both sides of revenue:
   - Demand and catalog: compare each product before and after any change in the change
     history (who changed what, when), and check hidden products.
   - Inventory: for every product compute days of stock left = stock / average daily orders,
     find products that are out of stock (stock 0) or will run out within a week, and read
     the restock orders before proposing any restock (do not re-order what is already open).
3. Propose fixes ONLY with update_price, update_status and create_restock_order. They do not
   run: they are queued for a human to approve. Give a one-sentence reason and the evidence.
   Propose only changes the data supports; "no change needed" is a valid answer.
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
    "query result: {}. Compute each one with run_sql (or take it from a tool result), or remove "
    "it. Then reply with the corrected final summary in the same format. Do not propose the same "
    "changes again; they are already queued."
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
    ) -> None:
        self.model = model
        self.db = db
        self.http = store_http
        self.max_steps = max_steps
        self.sleep = sleep
        self.clock = clock
        self._sandboxes: dict[str, SqlSandbox] = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="run")

    def submit(self, fn: Callable[[str], None], run_id: str) -> None:
        self._pool.submit(fn, run_id)

    def _client(self, tracer: Tracer) -> StoreClient:
        return StoreClient(self.http, sleep=self.sleep, on_retry=tracer.store_retry_hook)

    def start(self, request: str) -> str:
        run_id = self.db.create_run(request)
        Tracer(self.db, run_id).emit("run_started", request=request, model=self.model.name)
        return run_id

    # Phase 1: investigate (and propose)
    def investigate(self, run_id: str) -> None:
        tracer = Tracer(self.db, run_id)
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
            text = self._grounded_summary(ctx, messages)
            self.db.update_run(run_id, messages=[m.to_dict() for m in messages], diagnosis=text)
            if self.db.proposals(run_id, "pending"):
                self.db.update_run(run_id, status="awaiting_review", stage="awaiting_review")
                tracer.emit("awaiting_review", pending=len(self.db.proposals(run_id, "pending")))
            else:
                self.db.update_run(run_id, status="executing", stage="executing")
                self.execute(run_id)
        except Exception as exc:  # noqa: BLE001 - a background run must record any failure
            self.fail(run_id, exc)

    def _grounded_summary(self, ctx: ToolContext, messages: list[Message]) -> str:
        """Run the agent; if its summary has numbers no tool returned, send them back (max 2x)."""
        text = self._agent_turns(ctx, messages)
        for attempt in range(GROUNDING_REPAIRS + 1):
            run = self.db.get_run(ctx.run_id)
            sources = grounding_sources(
                run, self.db.proposals(ctx.run_id), self.db.events(ctx.run_id)
            )
            check = check_grounding(text, sources)
            ctx.tracer.emit("grounding_check", attempt=attempt, **check)
            if not check["ungrounded"] or attempt == GROUNDING_REPAIRS:
                return text
            messages.append(
                Message("user", text=GROUNDING_REPAIR.format(", ".join(check["ungrounded"])))
            )
            text = self._agent_turns(ctx, messages)
        return text

    def _agent_turns(self, ctx: ToolContext, messages: list[Message]) -> str:
        specs = tool_specs()
        for step in range(self.max_steps):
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
                return msg.text
            for call in msg.tool_calls:
                result = dispatch(ctx, call)
                messages.append(
                    Message("tool", tool_call_id=call.id, tool_name=call.name, result=result)
                )
            self.db.update_run(ctx.run_id, messages=[m.to_dict() for m in messages])
        last = next((m.text for m in reversed(messages) if m.role == "assistant" and m.text), "")
        return f"[Stopped: step limit of {self.max_steps} reached before a final summary.]\n{last}"

    # Phase 2: execute approved changes, verify, report
    def execute(self, run_id: str) -> None:
        tracer = Tracer(self.db, run_id)
        try:
            client = self._client(tracer)
            executor = Executor(client, sleep=self.sleep, clock=self.clock)
            for p in self.db.proposals(run_id):
                if p["status"] not in ("approved", "edited") or p["result"]:
                    continue
                args = p["final_args"] or p["args"]
                result = self._already_applied(client, p, args) if p["started_at"] else None
                if result is None:
                    self.db.update_proposal(p["id"], started_at=now())
                    tagged = {**args, "reason": f"[{p['id']}] {p['reason']}"}
                    result = asdict(executor.execute(p["tool"], tagged))
                self.db.update_proposal(p["id"], result=result)
                tracer.emit("write_result", proposal_id=p["id"], **result)
            self.finish(run_id)
        except Exception as exc:  # noqa: BLE001 - a background run must record any failure
            self.fail(run_id, exc)

    def _already_applied(self, client: StoreClient, p: dict, args: dict) -> dict | None:
        """After a restart mid-write: was it applied before we crashed? (never re-order stock)"""
        pid, field = args["product_id"], WRITE_FIELD[p["tool"]]
        base = {"tool": p["tool"], "args": args, "attempts": 0, "steps": ["found after restart"]}
        if p["tool"] == "create_restock_order":
            for order in client.restock_orders(product_id=pid):
                if order["reason"].startswith(f"[{p['id']}]"):
                    detail = f"order {order['id']} was placed before the restart"
                    return {**base, "outcome": "succeeded", "detail": detail, "readback": order}
            return None
        product = client.get_product(pid)
        have, want = product[field], args[field]
        if field == "price":
            have, want = round(float(have), 2), round(float(want), 2)
        if have == want:
            detail = f"{field} already reads {product[field]} (applied before the restart)"
            return {**base, "outcome": "succeeded", "detail": detail, "readback": product}
        return None

    def finish(self, run_id: str) -> None:
        run = self.db.get_run(run_id)
        report = build_report(run, self.db.proposals(run_id), self.db.events(run_id))
        self.db.update_run(run_id, status="completed", stage="done", report=report)
        Tracer(self.db, run_id).emit("run_finished", overall_status=report["overall_status"])
        self._sandboxes.pop(run_id, None)

    def fail(self, run_id: str, exc: BaseException) -> None:
        error = f"{type(exc).__name__}: {exc}"
        Tracer(self.db, run_id).emit("error", error=error)
        self.db.update_run(run_id, error=error)
        run = self.db.get_run(run_id)
        report = build_report(run, self.db.proposals(run_id), self.db.events(run_id))
        self.db.update_run(run_id, status="failed", stage="done", report=report)
        self._sandboxes.pop(run_id, None)

    def recover(self) -> list[str]:
        """Resume runs a previous process left mid-phase. Paused runs need nothing."""
        resumed = []
        for run_id in self.db.runs_with_status("running"):
            self.submit(self.investigate, run_id)
            resumed.append(run_id)
        for run_id in self.db.runs_with_status("reviewing"):  # crashed while saving a review
            if self.db.proposals(run_id, "pending"):
                self.db.update_run(run_id, status="awaiting_review", stage="awaiting_review")
            else:
                self.db.update_run(run_id, status="executing", stage="executing")
        for run_id in self.db.runs_with_status("executing"):
            self.submit(self.execute, run_id)
            resumed.append(run_id)
        return resumed
