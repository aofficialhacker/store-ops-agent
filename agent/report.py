"""Final report: model's diagnosis + code-built outcome table + code-decided overall status.

The model writes the diagnosis text. Everything about what happened to the store (which
changes ran, verified values, the overall status) is built here from the database, so the
model cannot report a failed write as a success.

Grounding check: every number in the diagnosis must appear, at the precision written, in a
tool or SQL result of this run (or the request, a policy limit, or a proposed value). It
proves a number came from data; it cannot prove the number is used in the right context.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agent.policy import DEFAULT_LIMITS

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:T[\d:.]+Z?)?")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
_TEXT_NUM = re.compile(r"(?<![\w.-])-?\$?\d[\d,]*(?:\.\d+)?%?")  # skips SKU-001, RO-002
_SOURCE_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def numbers_in_text(text: str) -> list[str]:
    text = _LIST_MARKER.sub(" ", _ISO_DATE.sub(" ", text))
    return [m.group().rstrip(".,") for m in _TEXT_NUM.finditer(text)]


def source_numbers(sources: list[str]) -> set[float]:
    found: set[float] = set()
    for s in sources:
        found.update(float(n) for n in _SOURCE_NUM.findall(s.replace(",", "")))
    return found


def is_grounded(token: str, pool: set[float]) -> bool:
    raw = token.replace("$", "").replace(",", "").rstrip("%").lstrip("-")
    value = float(raw)
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    candidates = {abs(y) for y in pool}
    if token.endswith("%"):
        candidates |= {abs(y) * 100 for y in pool}
    return any(round(y, decimals) == value for y in candidates)


def check_grounding(text: str, sources: list[str]) -> dict[str, Any]:
    pool = source_numbers(sources)
    tokens = numbers_in_text(text)
    ungrounded = sorted({t for t in tokens if not is_grounded(t, pool)})
    return {"numbers_checked": len(tokens), "ungrounded": ungrounded}


def grounding_sources(run: dict, proposals: list[dict], events: list[dict]) -> list[str]:
    sources = [
        run["request"],
        str(DEFAULT_LIMITS.max_price_change_pct),
        str(DEFAULT_LIMITS.max_restock_total),
    ]
    sources += [json.dumps(e["payload"].get("output")) for e in events if e["type"] == "tool_call"]
    sources += [json.dumps(p["args"]) for p in proposals]
    return sources


def _change_row(p: dict) -> dict[str, Any]:
    field = next(k for k in p["args"] if k != "product_id")
    requested = (p["final_args"] or p["args"])[field]
    result = p["result"] or {}
    readback = result.get("readback") or {}
    return {
        "proposal_id": p["id"],
        "tool": p["tool"],
        "product_id": p["args"]["product_id"],
        "field": field,
        "requested": requested,
        "review": p["status"],
        "comment": p["comment"],
        "outcome": result.get("outcome", "not_applied"),
        "verified_value": readback.get(field),
        "detail": result.get("detail", ""),
    }


def overall_status(rows: list[dict], error: str | None) -> str:
    if error:
        return "error"
    approved = [r for r in rows if r["review"] in ("approved", "edited")]
    ok = [r for r in approved if r["outcome"] == "succeeded"]
    if not approved:
        return "no_changes"
    if len(ok) == len(approved):
        return "success"
    return "failed" if not ok else "partial_failure"


def build_report(run: dict, proposals: list[dict], events: list[dict]) -> dict[str, Any]:
    rows = [_change_row(p) for p in proposals if p["status"] != "superseded"]
    status = overall_status(rows, run.get("error"))
    approved = [r for r in rows if r["review"] in ("approved", "edited")]
    ok = [r for r in approved if r["outcome"] == "succeeded"]
    calls = [e["payload"] for e in events if e["type"] == "model_call"]
    return {
        "run_id": run["id"],
        "request": run["request"],
        "overall_status": status,
        "summary": f"{len(ok)} of {len(approved)} approved changes verified by read-back"
        + (
            f"; FAILED: {', '.join(r['proposal_id'] for r in approved if r not in ok)}"
            if len(ok) < len(approved)
            else ""
        ),
        "diagnosis": run["diagnosis"],
        "changes": rows,
        "blocked_by_policy": [
            {
                "tool": e["payload"]["tool"],
                "args": e["payload"]["args"],
                "reasons": e["payload"]["reasons"],
            }
            for e in events
            if e["type"] == "policy_decision" and e["payload"]["verdict"] == "block"
        ],
        "grounding": check_grounding(run["diagnosis"], grounding_sources(run, proposals, events)),
        "usage": {
            "model_calls": len(calls),
            "input_tokens": sum(c.get("input_tokens", 0) for c in calls),
            "output_tokens": sum(c.get("output_tokens", 0) for c in calls),
        },
        "error": run.get("error"),
    }
