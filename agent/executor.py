"""Apply one approved write, then read the store back to prove it took effect.

A 200 from the store is never treated as success. Each write ends:
- `succeeded` only when a fresh read shows the requested value;
- `failed` when the store refused it, a re-check stopped it, or a fresh read shows it did not
  apply;
- `unknown` when it was sent but we cannot tell whether it applied (lost response, failed
  verification read, an order we cannot find). Unknown is never guessed and never resent.
Before writing, before every price retry, and before every automatic resend after a 429, the
policy runs again on a fresh read, because the store may have changed since approval.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from agent.policy import ProductFacts, decide
from agent.store_client import StoreClient, StoreError

Outcome = Literal["succeeded", "failed", "unknown"]


class WriteRejectedError(Exception):
    """The store gave a definite refusal (4xx) to the write itself."""


class RetryAbortedError(Exception):
    """A re-check before resending found the store changed or the policy now blocks it."""


@dataclass
class WriteResult:
    tool: str
    args: dict[str, Any]
    outcome: Outcome
    detail: str
    readback: dict[str, Any] | None = None  # what the store shows after the write
    attempts: int = 0  # write attempts made by the executor
    http_sends: int = 0  # write requests actually sent, including automatic resends after a 429
    lost_responses: int = 0  # sent writes whose response never arrived
    steps: list[str] = field(default_factory=list)  # short log, goes to the trace


def outcome_unknown(exc: StoreError) -> bool:
    """Timeout / connection error / 5xx / unreadable body: it may or may not have applied."""
    return exc.status == 0 or exc.status >= 500


def tag_of(reason: str) -> str:
    """Writes carry their proposal id as a '[P-xxxx]' prefix in the reason."""
    return reason.split("]", 1)[0] + "]" if reason.startswith("[") else reason


def find_tagged_orders(client: StoreClient, product_id: str, reason: str) -> list[dict]:
    tag = tag_of(reason)
    return [o for o in client.restock_orders(product_id=product_id) if o["reason"].startswith(tag)]


def tagged_change(client: StoreClient, product_id: str, field_: str, reason: str) -> dict | None:
    """The store's own audit log entry for this write, if it ever applied."""
    tag = tag_of(reason)
    hits = [
        e
        for e in client.change_history(product_id=product_id)
        if e["field"] == field_ and e["note"].startswith(tag)
    ]
    return hits[-1] if hits else None


def check_orders(orders: list[dict], qty: int) -> tuple[Outcome, str, dict | None]:
    if not orders:
        return "unknown", "no order with this proposal's tag found", None
    if len(orders) > 1:
        total = sum(o["total_cost"] for o in orders)
        ids = ", ".join(o["id"] for o in orders)
        return (
            "failed",
            f"{len(orders)} orders carry this tag ({ids}, ${total:,.2f} in total)",
            None,
        )
    order = orders[0]
    if order["quantity"] == qty and order["status"] == "open":
        detail = f"order {order['id']} verified: {qty} units, ${order['total_cost']:,.2f}, open"
        return "succeeded", detail, order
    detail = (
        f"order {order['id']} reads {order['quantity']} units, {order['status']} "
        f"(requested {qty} units, open)"
    )
    return "failed", detail, order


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
        r = WriteResult(tool=tool, args=dict(args), outcome="failed", detail="")
        try:
            before = self.client.get_product(args["product_id"])
            blocked = self._blocked(tool, args, before)
            if blocked:
                r.detail, r.readback = f"blocked by policy re-check at execution: {blocked}", before
                return r
            handler = {
                "update_price": self._price,
                "update_status": self._status,
                "create_restock_order": self._restock,
            }[tool]
            handler(args, r, before)
        except RetryAbortedError as exc:
            r.outcome, r.detail = "failed", f"not resent: {exc}"
        except WriteRejectedError as exc:
            r.outcome, r.detail = "failed", f"store rejected the write: {exc}"
        except StoreError as exc:
            if r.attempts:  # the write went out; only the check-read failed
                r.outcome = "unknown"
                r.detail = (
                    f"the write was sent but could not be verified ({exc}); "
                    "check the store before trying again"
                )
            else:
                r.outcome = "failed"
                r.detail = f"could not read the product before writing ({exc}); nothing was sent"
        return r

    @staticmethod
    def _blocked(tool: str, args: dict[str, Any], product: dict) -> str:
        decision = decide(tool, "write", args, ProductFacts.from_api(product))
        return "; ".join(decision.reasons) if decision.verdict == "block" else ""

    def _recheck(
        self, tool: str, args: dict[str, Any], before: dict, r: WriteResult
    ) -> Callable[[], None]:
        """The check run right before any automatic resend after a 429."""

        def check() -> None:
            try:
                now = self.client.get_product(args["product_id"])
            except StoreError as exc:  # could not look: do not resend (the 429 applied nothing)
                raise RetryAbortedError(
                    f"could not re-check the store before resending ({exc})"
                ) from exc
            if tool == "update_price" and round(now["price"], 2) != round(before["price"], 2):
                raise RetryAbortedError(f"price changed by someone else to {now['price']:.2f}")
            blocked = self._blocked(tool, args, now)
            if blocked:
                raise RetryAbortedError(f"policy re-check before resending blocked it: {blocked}")
            r.http_sends += 1  # the automatic resend that follows

        return check

    def _send(self, r: WriteResult, label: str, write: Callable[[], Any]) -> Any:
        """Send one write. A lost response is not a failure: the read-back decides."""
        r.attempts += 1
        r.http_sends += 1
        try:
            return write()
        except StoreError as exc:
            if not outcome_unknown(exc):
                raise WriteRejectedError(str(exc)) from exc
            r.lost_responses += 1
            r.steps.append(f"{label}: no usable response ({exc}); reading the store back")
            return None

    def _price(self, args: dict[str, Any], r: WriteResult, before: dict) -> None:
        pid, want = args["product_id"], round(float(args["price"]), 2)
        original = round(float(before["price"]), 2)
        reason, check = args.get("reason", ""), self._recheck("update_price", args, before, r)
        for attempt in range(1, self.price_retries + 2):
            lost_before = r.lost_responses
            self._send(
                r, f"attempt {attempt}", lambda: self.client.set_price(pid, want, reason, check)
            )
            r.readback = self.client.get_product(pid)
            got = round(float(r.readback["price"]), 2)
            r.steps.append(f"attempt {attempt}: PATCH price {want:.2f} -> read back {got:.2f}")
            if got == want:
                r.outcome, r.detail = "succeeded", f"price verified at {got:.2f}"
                return
            if self._price_stop(args, r, got, original, lost=r.lost_responses > lost_before):
                return
        r.detail = (
            f"store answered OK each time but price still reads {got:.2f} "
            f"(requested {want:.2f}) after {r.attempts} attempts; nothing was applied"
        )

    def _price_stop(
        self, args: dict[str, Any], r: WriteResult, got: float, original: float, lost: bool
    ) -> bool:
        """After a read-back that does not show our price: is a retry still safe?"""
        want = round(float(args["price"]), 2)
        if lost:  # the request may still land: never send another on top of it
            r.outcome = "unknown"
            r.detail = (
                f"the price request got no usable response and the price reads {got:.2f} "
                f"(requested {want:.2f}); it may still land, so it was NOT resent. Check the store"
            )
            return True
        if got != original:
            r.detail = (
                f"price changed by someone else to {got:.2f} during the write "
                f"(was {original:.2f}, requested {want:.2f}); not retrying"
            )
            return True
        landed = tagged_change(self.client, args["product_id"], "price", args.get("reason", ""))
        if landed is not None:  # it did apply, then someone set the old price back
            r.detail = (
                f"applied ({landed['id']}) but then changed back to {got:.2f} by someone else; "
                "not re-applied"
            )
            return True
        blocked = self._blocked("update_price", args, r.readback or {})
        if blocked:
            r.detail = f"policy re-check before retry blocked it: {blocked}"
            return True
        return False

    def _status(self, args: dict[str, Any], r: WriteResult, before: dict) -> None:
        pid, want = args["product_id"], args["status"]
        reason, check = args.get("reason", ""), self._recheck("update_status", args, before, r)
        self._send(r, "PATCH status", lambda: self.client.set_status(pid, want, reason, check))
        r.readback, got = self.wait_for_status(pid, want, r.steps)
        if got == want:
            r.outcome, r.detail = "succeeded", f"status verified as {got}"
            return
        r.outcome = "unknown" if r.lost_responses else "failed"
        r.detail = (
            f"status still reads {got} {self.status_timeout:.0f}s after the update "
            f"(requested {want}); not verified, it may still propagate later"
        )

    def wait_for_status(self, pid: str, want: str, steps: list[str]) -> tuple[dict, str]:
        """Poll through the store's propagation lag. Returns the last product read."""
        deadline = self.clock() + self.status_timeout
        while True:
            product = self.client.get_product(pid)
            steps.append(f"poll: status reads {product['status']}")
            if product["status"] == want or self.clock() >= deadline:
                return product, product["status"]
            self.sleep(self.poll_every)

    def _restock(self, args: dict[str, Any], r: WriteResult, before: dict) -> None:
        pid, qty, reason = args["product_id"], int(args["quantity"]), args.get("reason", "")
        check = self._recheck("create_restock_order", args, before, r)
        # Sent once and never resent by us: a second POST would place a second order.
        sent = self._send(
            r, "POST order", lambda: self.client.create_restock(pid, qty, reason, check)
        )
        # Always judge by every order carrying this proposal's tag: exactly one must exist.
        orders = find_tagged_orders(self.client, pid, reason)
        r.outcome, r.detail, r.readback = check_orders(orders, qty)
        if r.outcome == "succeeded" and sent and sent.get("id") not in (None, r.readback["id"]):
            r.outcome = "failed"
            r.detail = f"the store answered with order {sent['id']} but the tagged order is {r.readback['id']}"
        if r.outcome == "unknown":
            r.detail = (
                f"the order request got no usable response and {r.detail}; it was NOT resent. "
                f"Check the restock orders for '{tag_of(reason)}' before ordering again"
            )
