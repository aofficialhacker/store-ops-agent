"""Apply one approved write, then read the store back to prove it took effect.

A 200 from the store is never treated as success. Each write ends `succeeded` only when a
fresh read shows the requested value; otherwise `failed`, with what the store really shows.
Before writing, the policy runs again on a fresh read of the product, because the store may
have changed between approval and execution.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from agent.policy import ProductFacts, decide
from agent.store_client import StoreClient, StoreError

Outcome = Literal["succeeded", "failed"]


@dataclass
class WriteResult:
    tool: str
    args: dict[str, Any]
    outcome: Outcome
    detail: str
    readback: dict[str, Any] | None = None  # what the store shows after the write
    attempts: int = 0
    steps: list[str] = field(default_factory=list)  # short log, goes to the trace


class Executor:
    def __init__(
        self,
        client: StoreClient,
        price_retries: int = 2,
        status_timeout: float = 6.0,
        poll_every: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client = client
        self.price_retries = price_retries
        self.status_timeout = status_timeout
        self.poll_every = poll_every
        self.sleep = sleep
        self.clock = clock

    def execute(self, tool: str, args: dict[str, Any]) -> WriteResult:
        result = WriteResult(tool=tool, args=dict(args), outcome="failed", detail="")
        try:
            before = self.client.get_product(args["product_id"])
            decision = decide(tool, "write", args, ProductFacts.from_api(before))
            if decision.verdict == "block":
                result.detail = "blocked by policy re-check at execution: " + "; ".join(
                    decision.reasons
                )
                result.readback = before
                return result
            handler = {
                "update_price": self._price,
                "update_status": self._status,
                "create_restock_order": self._restock,
            }[tool]
            handler(args, result)
        except StoreError as exc:
            result.outcome = "failed"
            result.detail = f"store rejected the write: {exc}"
        return result

    def _price(self, args: dict[str, Any], r: WriteResult) -> None:
        pid, want = args["product_id"], round(float(args["price"]), 2)
        for attempt in range(1, self.price_retries + 2):
            r.attempts = attempt
            self.client.set_price(pid, want, args.get("reason", ""))
            r.readback = self.client.get_product(pid)
            got = round(float(r.readback["price"]), 2)
            r.steps.append(f"attempt {attempt}: PATCH price {want:.2f} -> read back {got:.2f}")
            if got == want:
                r.outcome, r.detail = "succeeded", f"price verified at {got:.2f}"
                return
        r.detail = (
            f"store returned 200 but price still reads {got:.2f} (requested {want:.2f}) "
            f"after {r.attempts} attempts; nothing was applied"
        )

    def _status(self, args: dict[str, Any], r: WriteResult) -> None:
        pid, want = args["product_id"], args["status"]
        r.attempts = 1
        self.client.set_status(pid, want, args.get("reason", ""))
        deadline = self.clock() + self.status_timeout
        while True:
            r.readback = self.client.get_product(pid)
            got = r.readback["status"]
            r.steps.append(f"poll: status reads {got}")
            if got == want:
                r.outcome, r.detail = "succeeded", f"status verified as {got}"
                return
            if self.clock() >= deadline:
                r.detail = (
                    f"status still reads {got} {self.status_timeout:.0f}s after the update "
                    f"(requested {want}); not verified, it may still propagate later"
                )
                return
            self.sleep(self.poll_every)

    def _restock(self, args: dict[str, Any], r: WriteResult) -> None:
        pid, qty = args["product_id"], int(args["quantity"])
        r.attempts = 1  # never resent: a second POST would place a second order
        order = self.client.create_restock(pid, qty, args.get("reason", ""))
        listed = [o for o in self.client.restock_orders(product_id=pid) if o["id"] == order["id"]]
        r.readback = listed[0] if listed else None
        if r.readback and r.readback["quantity"] == qty and r.readback["status"] == "open":
            r.outcome = "succeeded"
            r.detail = (
                f"order {order['id']} verified: {qty} units, ${r.readback['total_cost']:,.2f}, open"
            )
        else:
            r.detail = f"order {order.get('id')} was created but read-back did not match"
