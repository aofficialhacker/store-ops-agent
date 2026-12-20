"""Apply one approved write, then read the store back to prove it took effect.

A 200 from the store is never treated as success. Each write ends `succeeded` only when a
fresh read shows the requested value; `failed` when the store shows something else; `unknown`
when we cannot tell whether a restock order was placed (never guessed, never resent).
Before writing, and before every price retry, the policy runs again on a fresh read, because
the store may have changed since approval.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from agent.policy import ProductFacts, decide
from agent.store_client import StoreClient, StoreError

Outcome = Literal["succeeded", "failed", "unknown"]


@dataclass
class WriteResult:
    tool: str
    args: dict[str, Any]
    outcome: Outcome
    detail: str
    readback: dict[str, Any] | None = None  # what the store shows after the write
    attempts: int = 0
    steps: list[str] = field(default_factory=list)  # short log, goes to the trace


def outcome_unknown(exc: StoreError) -> bool:
    """Timeout / connection error / 5xx on a write: it may or may not have been applied."""
    return exc.status == 0 or exc.status >= 500


def tag_of(reason: str) -> str:
    """Writes carry their proposal id as a '[P-xxxx]' prefix in the reason."""
    return reason.split("]", 1)[0] + "]" if reason.startswith("[") else reason


def find_tagged_order(client: StoreClient, product_id: str, reason: str) -> dict | None:
    tag = tag_of(reason)
    orders = [
        o for o in client.restock_orders(product_id=product_id) if o["reason"].startswith(tag)
    ]
    return orders[-1] if orders else None


def check_order(order: dict | None, qty: int) -> tuple[Outcome, str]:
    if order is None:
        return "unknown", "no order with this proposal's tag found"
    if order["quantity"] == qty and order["status"] == "open":
        return (
            "succeeded",
            f"order {order['id']} verified: {qty} units, ${order['total_cost']:,.2f}, open",
        )
    return "failed", (
        f"order {order['id']} reads {order['quantity']} units, {order['status']} "
        f"(requested {qty} units, open)"
    )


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
            blocked = self._blocked(tool, args, before)
            if blocked:
                result.detail = f"blocked by policy re-check at execution: {blocked}"
                result.readback = before
                return result
            handler = {
                "update_price": self._price,
                "update_status": self._status,
                "create_restock_order": self._restock,
            }[tool]
            handler(args, result, before)
        except StoreError as exc:
            result.outcome = "failed"
            result.detail = f"store rejected the write: {exc}"
        return result

    @staticmethod
    def _blocked(tool: str, args: dict[str, Any], product: dict) -> str:
        decision = decide(tool, "write", args, ProductFacts.from_api(product))
        return "; ".join(decision.reasons) if decision.verdict == "block" else ""

    def _send(self, r: WriteResult, label: str, write: Callable[[], Any]) -> Any:
        """Send a write. A lost response is not a failure: the read-back decides."""
        try:
            return write()
        except StoreError as exc:
            if not outcome_unknown(exc):
                raise
            r.steps.append(f"{label}: response lost ({exc}); reading the store back")
            return None

    def _price(self, args: dict[str, Any], r: WriteResult, before: dict) -> None:
        pid, want = args["product_id"], round(float(args["price"]), 2)
        original = round(float(before["price"]), 2)
        reason = args.get("reason", "")
        for attempt in range(1, self.price_retries + 2):
            r.attempts = attempt
            self._send(r, f"attempt {attempt}", lambda: self.client.set_price(pid, want, reason))
            r.readback = self.client.get_product(pid)
            got = round(float(r.readback["price"]), 2)
            r.steps.append(f"attempt {attempt}: PATCH price {want:.2f} -> read back {got:.2f}")
            if got == want:
                r.outcome, r.detail = "succeeded", f"price verified at {got:.2f}"
                return
            if got != original:
                r.detail = (
                    f"price changed by someone else to {got:.2f} during the write "
                    f"(was {original:.2f}, requested {want:.2f}); not retrying"
                )
                return
            blocked = self._blocked("update_price", args, r.readback)
            if blocked:
                r.detail = f"policy re-check before retry blocked it: {blocked}"
                return
        r.detail = (
            f"store returned 200 but price still reads {got:.2f} (requested {want:.2f}) "
            f"after {r.attempts} attempts; nothing was applied"
        )

    def _status(self, args: dict[str, Any], r: WriteResult, _before: dict) -> None:
        pid, want = args["product_id"], args["status"]
        r.attempts = 1
        reason = args.get("reason", "")
        self._send(r, "PATCH status", lambda: self.client.set_status(pid, want, reason))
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

    def _restock(self, args: dict[str, Any], r: WriteResult, _before: dict) -> None:
        pid, qty, reason = args["product_id"], int(args["quantity"]), args.get("reason", "")
        r.attempts = 1  # never resent: a second POST would place a second order
        sent = self._send(r, "POST order", lambda: self.client.create_restock(pid, qty, reason))
        if sent is None:  # response lost: look the order up by its tag instead of guessing
            order = find_tagged_order(self.client, pid, reason)
        else:
            listed = [
                o for o in self.client.restock_orders(product_id=pid) if o["id"] == sent["id"]
            ]
            order = listed[0] if listed else None
        r.readback = order
        r.outcome, r.detail = check_order(order, qty)
        if r.outcome == "unknown":
            r.detail = (
                f"the order request's response was lost and {r.detail}; it was NOT resent. "
                f"Check the restock orders for '{tag_of(reason)}' before ordering again"
            )
