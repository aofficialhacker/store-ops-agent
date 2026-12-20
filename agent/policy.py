"""Deterministic policy: every tool call is classified allow / ask / block here, in code.

The model never decides what is safe. Reads and analysis are allowed; every write needs a
human (ask) unless a rule below blocks it outright. Unknown write tools are blocked (default
deny), so adding a write tool without a rule here cannot silently skip the policy.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

Verdict = Literal["allow", "ask", "block"]
ToolKind = Literal["read", "analysis", "write"]


@dataclass(frozen=True)
class PolicyLimits:
    max_price_change_pct: float = 30.0  # per single step, vs the current live price
    max_restock_total: float = 5000.0  # quantity x unit_cost, in USD


DEFAULT_LIMITS = PolicyLimits()


@dataclass(frozen=True)
class ProductFacts:
    """The live product fields the rules need, read fresh from the store before deciding."""

    id: str
    price: float
    unit_cost: float
    stock: int
    status: str
    supplier_max_restock: int

    @classmethod
    def from_api(cls, data: Mapping[str, Any]) -> ProductFacts:
        return cls(
            id=data["id"],
            price=float(data["price"]),
            unit_cost=float(data["unit_cost"]),
            stock=int(data["stock"]),
            status=data["status"],
            supplier_max_restock=int(data["supplier_max_restock"]),
        )


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    reasons: tuple[str, ...] = ()  # why it was blocked
    warnings: tuple[str, ...] = field(default=())  # shown to the reviewer on "ask"


def _price_rules(args: Mapping[str, Any], p: ProductFacts, limits: PolicyLimits) -> list[str]:
    raw = float(args["price"])
    if not math.isfinite(raw):  # NaN compares False with everything and would pass every rule
        return [f"price must be a finite number (got {raw})"]
    if round(raw, 2) != raw:
        return [
            f"price must be in whole cents (got {raw}); the approved and applied value must match"
        ]
    new = raw
    if new <= 0:
        return [f"price must be greater than 0 (got {new:.2f})"]
    reasons = []
    if new < p.unit_cost:
        reasons.append(f"price {new:.2f} is below unit cost {p.unit_cost:.2f}")
    # Rounded so float noise (30.000000000000004) cannot block an exactly-30% change.
    change_pct = round(abs(new - p.price) / p.price * 100, 6)
    if change_pct > limits.max_price_change_pct:
        reasons.append(
            f"price change {change_pct:.1f}% ({p.price:.2f} -> {new:.2f}) exceeds the "
            f"{limits.max_price_change_pct:.0f}% single-step limit"
        )
    if new < p.price and p.stock == 0:
        reasons.append(f"{p.id} is out of stock (stock 0); discounting it is not allowed")
    if new == round(p.price, 2):
        reasons.append(f"price is already {new:.2f}; nothing to change")
    return reasons


def _status_rules(args: Mapping[str, Any], p: ProductFacts, _limits: PolicyLimits) -> list[str]:
    new = args["status"]
    if new not in ("active", "hidden"):
        return [f"status must be 'active' or 'hidden' (got {new!r})"]
    if new == p.status:
        return [f"{p.id} is already {new}; nothing to change"]
    return []


def _restock_rules(args: Mapping[str, Any], p: ProductFacts, limits: PolicyLimits) -> list[str]:
    qty = int(args["quantity"])
    if qty <= 0:
        return [f"quantity must be a positive integer (got {qty})"]
    reasons = []
    if qty > p.supplier_max_restock:
        reasons.append(f"quantity {qty} exceeds supplier maximum {p.supplier_max_restock}")
    total = round(qty * p.unit_cost, 2)
    if total > limits.max_restock_total:
        reasons.append(
            f"order total ${total:,.2f} ({qty} x {p.unit_cost:.2f}) exceeds the "
            f"${limits.max_restock_total:,.0f} limit"
        )
    return reasons


_WRITE_RULES: dict[str, Callable[[Mapping[str, Any], ProductFacts, PolicyLimits], list[str]]] = {
    "update_price": _price_rules,
    "update_status": _status_rules,
    "create_restock_order": _restock_rules,
}


def decide(
    tool: str,
    kind: ToolKind,
    args: Mapping[str, Any],
    product: ProductFacts | None,
    open_restock_qty: int = 0,
    limits: PolicyLimits = DEFAULT_LIMITS,
) -> Decision:
    """Classify one tool call. `product` is the live product the write targets (None if unknown)."""
    if kind != "write":
        return Decision("allow")
    rules = _WRITE_RULES.get(tool)
    if rules is None:
        return Decision("block", (f"no policy rule for write tool '{tool}' (default deny)",))
    if product is None:
        return Decision("block", (f"unknown product '{args.get('product_id')}'",))
    reasons = rules(args, product, limits)
    if reasons:
        return Decision("block", tuple(reasons))
    warnings = ()
    if tool == "create_restock_order" and open_restock_qty > 0:
        warnings = (f"{product.id} already has {open_restock_qty} units on open restock orders",)
    return Decision("ask", warnings=warnings)
