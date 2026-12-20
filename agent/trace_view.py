"""Print a run's trace as one line per event: `uv run python -m agent.trace_view <run_id>`."""

from __future__ import annotations

import json
import sys

import httpx


def line(e: dict) -> str:
    p, kind = e["payload"], e["type"]
    if kind == "model_call":
        calls = ", ".join(c["name"] for c in p["tool_calls"]) or "final answer"
        return (
            f"model  {p['latency_ms']:>7.0f}ms  in={p['input_tokens']} out={p['output_tokens']}"
            f"  -> {calls}"
        )
    if kind == "tool_call":
        out = json.dumps(p["output"], default=str)
        return f"tool   {p['latency_ms']:>7.0f}ms  {p['tool']} {json.dumps(p['args'])[:90]} => {out[:80]}"
    if kind == "policy_decision":
        why = "; ".join(p.get("reasons") or p.get("warnings") or [])
        return f"policy {p['verdict'].upper():>9}  {p['tool']} {json.dumps(p['args'])} {why}"
    if kind == "write_result":
        args = {k: v for k, v in p["args"].items() if k != "reason"}
        steps = " | ".join(p.get("steps", []))
        return f"write  {p['outcome'].upper():>9}  {p['tool']} {json.dumps(args)}: {p['detail']} ({steps})"
    if kind == "store_retry":
        return f"retry  {p['method']} {p['path']} attempt {p['attempt']} ({p['why']}, wait {p['wait_s']:.1f}s)"
    rest = {k: v for k, v in p.items() if k not in ("request",)}
    return f"{kind:<6} {json.dumps(rest, default=str)[:140]}"


def main() -> None:
    run_id = sys.argv[1]
    base = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8200"
    for e in httpx.get(f"{base}/runs/{run_id}/events").json():
        print(f"{e['seq']:>3} {line(e)}")


if __name__ == "__main__":
    main()
