"""Final report: model's diagnosis + code-built outcome table + code-decided overall status.

The model writes the diagnosis text. Everything about what happened to the store (which
changes ran, verified values, the overall status) is built here from the database, so the
model cannot report a failed write as a success. The grounding check is in grounding.py.
"""

from __future__ import annotations

from typing import Any

from agent.grounding import check_grounding, grounding_sources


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


def _summary(approved: list[dict], grounding: dict) -> str:
    ok = [r for r in approved if r["outcome"] == "succeeded"]
    parts = [f"{len(ok)} of {len(approved)} approved changes verified by read-back"]
    unknown = [r["proposal_id"] for r in approved if r["outcome"] == "unknown"]
    failed = [r["proposal_id"] for r in approved if r["outcome"] not in ("succeeded", "unknown")]
    if failed:
        parts.append(f"FAILED: {', '.join(failed)}")
    if unknown:
        parts.append(f"OUTCOME UNKNOWN (check the store, not resent): {', '.join(unknown)}")
    if not grounding["grounded"]:
        parts.append(
            "WARNING: numbers in the diagnosis not backed by data: "
            + ", ".join(grounding["ungrounded"])
        )
    return "; ".join(parts)


def build_report(run: dict, proposals: list[dict], events: list[dict]) -> dict[str, Any]:
    rows = [_change_row(p) for p in proposals if p["status"] != "superseded"]
    status = overall_status(rows, run.get("error"))
    approved = [r for r in rows if r["review"] in ("approved", "edited")]
    calls = [e["payload"] for e in events if e["type"] == "model_call"]
    # The check made when the diagnosis was written (before any [unverified] tags were added);
    # computed here only for runs that never stored one (e.g. they failed before that point).
    grounding = run.get("grounding") or check_grounding(
        run["diagnosis"], grounding_sources(run, proposals, events)
    )
    return {
        "run_id": run["id"],
        "request": run["request"],
        "overall_status": status,
        "summary": _summary(approved, grounding),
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
        "grounding": grounding,
        "usage": {
            "model_calls": len(calls),
            "input_tokens": sum(c.get("input_tokens", 0) for c in calls),
            "output_tokens": sum(c.get("output_tokens", 0) for c in calls),
        },
        "error": run.get("error"),
    }
