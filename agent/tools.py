"""All tools in one registry, and `dispatch()`: the single gate every model tool call passes.

dispatch = validate input (pydantic) -> policy.decide -> allow: run it / block: tell the model
why / ask: store a proposal for human review. Write tools have no handler here at all: they
are only ever executed later by the executor, after approval.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from agent.analysis import SqlError, SqlSandbox
from agent.models.base import ToolCall, ToolSpec
from agent.policy import ProductFacts, ToolKind, decide
from agent.runs_db import RunsDB
from agent.store_client import StoreClient, StoreError
from agent.trace import Tracer


@dataclass
class ToolContext:
    run_id: str
    round_no: int
    client: StoreClient
    sandbox: SqlSandbox
    db: RunsDB
    tracer: Tracer


# Inputs
class ListProducts(BaseModel):
    category: Literal["audio", "home_office", "accessories"] | None = None
    status: Literal["active", "hidden"] | None = None


class GetProduct(BaseModel):
    product_id: str = Field(description="e.g. SKU-001")


class ChangeHistory(BaseModel):
    product_id: str | None = None
    since: str | None = Field(default=None, description="ISO timestamp prefix, e.g. 2026-11-15")


class RestockOrders(BaseModel):
    product_id: str | None = None
    status: Literal["open", "received", "cancelled"] | None = None


class RunSql(BaseModel):
    sql: str = Field(description="One read-only SELECT or WITH query (SQLite dialect).")
    purpose: str = Field(description="What this query is meant to show.")


class _WriteBase(BaseModel):
    product_id: str
    reason: str = Field(description="Why this change fixes the problem, in one sentence.")
    evidence: str = Field(description="The query results / tool outputs that support it.")


class UpdatePrice(_WriteBase):
    price: float = Field(description="New price in USD.")


class UpdateStatus(_WriteBase):
    status: Literal["active", "hidden"]


class CreateRestockOrder(_WriteBase):
    quantity: int = Field(description="Units to order.")


@dataclass(frozen=True)
class Tool:
    name: str
    kind: ToolKind
    description: str
    input_model: type[BaseModel]
    handler: Callable[[ToolContext, Any], Any] | None = None  # None for writes

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.input_model.model_json_schema())


def _sql(ctx: ToolContext, a: RunSql) -> Any:
    return ctx.sandbox.run(a.sql)


_TOOL_LIST = [
    Tool(
        "list_products",
        "read",
        "Live catalog: price, unit_cost, stock, status, supplier max.",
        ListProducts,
        lambda c, a: c.client.list_products(**a.model_dump()),
    ),
    Tool(
        "get_product",
        "read",
        "One live product.",
        GetProduct,
        lambda c, a: c.client.get_product(a.product_id),
    ),
    Tool(
        "get_change_history",
        "read",
        "Price/status audit log (who changed what, when).",
        ChangeHistory,
        lambda c, a: c.client.change_history(**a.model_dump()),
    ),
    Tool(
        "get_restock_orders",
        "read",
        "Restock orders (open, received, cancelled).",
        RestockOrders,
        lambda c, a: c.client.restock_orders(**a.model_dump()),
    ),
    Tool(
        "run_sql",
        "analysis",
        "Read-only SQL over the store snapshot. Tables:\n" + SqlSandbox.schema(),
        RunSql,
        _sql,
    ),
    Tool(
        "update_price", "write", "Propose a price change (queued for human approval).", UpdatePrice
    ),
    Tool(
        "update_status",
        "write",
        "Propose showing/hiding a product (queued for approval).",
        UpdateStatus,
    ),
    Tool(
        "create_restock_order",
        "write",
        "Propose a restock order (queued for approval).",
        CreateRestockOrder,
    ),
]
TOOLS: dict[str, Tool] = {t.name: t for t in _TOOL_LIST}
WRITE_FIELD = {
    "update_price": "price",
    "update_status": "status",
    "create_restock_order": "quantity",
}


def tool_specs() -> list[ToolSpec]:
    return [t.spec() for t in _TOOL_LIST]


def dispatch(ctx: ToolContext, call: ToolCall) -> dict[str, Any]:
    """Run one model tool call through validation and policy. Returns what the model sees."""
    tool = TOOLS.get(call.name)
    if tool is None:
        return {"error": f"unknown tool '{call.name}'"}
    try:
        args = tool.input_model.model_validate(call.args)
    except ValidationError as exc:
        return {"error": f"invalid input: {exc.errors(include_url=False)}"}
    with ctx.tracer.timed() as t:
        if tool.kind == "write":
            output = _propose(ctx, tool, args)
        else:
            ctx.tracer.emit("policy_decision", tool=tool.name, args=call.args, verdict="allow")
            try:
                output = {"result": tool.handler(ctx, args)}  # type: ignore[misc]
            except (StoreError, SqlError) as exc:
                output = {"error": str(exc)}
    ctx.tracer.emit("tool_call", tool=tool.name, args=call.args, output=output, **t)
    return output


def _facts(tool: str, change: dict[str, Any], p: ProductFacts | None) -> dict[str, Any]:
    """Numbers about a proposed change computed in code, so the model can quote them exactly."""
    if p is None:
        return {}
    if tool == "update_price":
        pct = round((change["price"] - p.price) / p.price * 100, 1)
        return {"current_price": p.price, "unit_cost": p.unit_cost, "change_pct": pct}
    if tool == "create_restock_order":
        total = round(change["quantity"] * p.unit_cost, 2)
        return {"unit_cost": p.unit_cost, "order_total": total, "current_stock": p.stock}
    return {"current_status": p.status}


def _propose(ctx: ToolContext, tool: Tool, args: Any) -> dict[str, Any]:
    change = {
        "product_id": args.product_id,
        WRITE_FIELD[tool.name]: getattr(args, WRITE_FIELD[tool.name]),
    }
    try:
        product = ProductFacts.from_api(ctx.client.get_product(args.product_id))
        open_qty = sum(
            o["quantity"]
            for o in ctx.client.restock_orders(product_id=args.product_id, status="open")
        )
    except StoreError as exc:
        if exc.status != 404:
            return {"error": f"could not read {args.product_id} to check policy: {exc}"}
        product, open_qty = None, 0
    decision = decide(tool.name, "write", change, product, open_qty)
    ctx.tracer.emit(
        "policy_decision",
        tool=tool.name,
        args=change,
        verdict=decision.verdict,
        reasons=list(decision.reasons),
        warnings=list(decision.warnings),
    )
    facts = _facts(tool.name, change, product)
    if decision.verdict == "block":
        return {
            "blocked": True,
            "reasons": list(decision.reasons),
            "facts": facts,
            "note": "Not queued. Revise the change or drop it.",
        }
    clash = _clashing(ctx, tool.name, args.product_id)
    if clash and clash["status"] in ("approved", "edited"):
        return {"error": f"{clash['id']} for {args.product_id} is already approved; not queued"}
    if clash:
        ctx.db.update_proposal(clash["id"], status="superseded")
    pid = ctx.db.add_proposal(
        ctx.run_id,
        ctx.round_no,
        tool.name,
        change,
        reason=args.reason,
        evidence=args.evidence,
        warnings=list(decision.warnings),
        facts=facts,
    )
    ctx.tracer.emit(
        "proposal_created",
        proposal_id=pid,
        tool=tool.name,
        args=change,
        reason=args.reason,
        evidence=args.evidence,
        warnings=list(decision.warnings),
    )
    return {
        "queued_for_approval": True,
        "proposal_id": pid,
        "facts": facts,
        "warnings": list(decision.warnings),
        "superseded": clash["id"] if clash else None,
    }


def _clashing(ctx: ToolContext, tool: str, product_id: str) -> dict | None:
    for p in ctx.db.proposals(ctx.run_id):
        same = p["tool"] == tool and p["args"]["product_id"] == product_id
        if same and p["status"] in ("pending", "approved", "edited"):
            return p
    return None
