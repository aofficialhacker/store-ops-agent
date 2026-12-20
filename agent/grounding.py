"""Grounding check: is every number in a piece of model text backed by this run's data?

Evidence = the request, the policy limits, proposed values, and the DATA VALUES of successful
tool results (SQL cell values, product / history / order fields, code-computed facts). Column
names, dictionary keys, error messages and row counts are not evidence: `SELECT 99999` names
its column "99999", which proves nothing.

A number in the text is backed when some evidence value, rounded to the precision written,
equals it (percentages may also match a fraction x 100; "1.5M" means 1,500,000). ISO dates
must appear in the evidence. Numbers inside identifiers (SKU-019, RO-002, run ids) are neither
checked nor used as evidence. Signs are ignored on purpose: "fell 28.8%" states -28.8 in
words. It proves a number came out of a tool, not that it is used in the right sentence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from agent.policy import DEFAULT_LIMITS

_DATE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?:T[\d:.]+Z?)?")
_LIST_MARKER = re.compile(r"^[ \t]*\d+[.)][ \t]", re.MULTILINE)
_NUMBER = re.compile(
    # Not inside an identifier ("SKU-019", "rev_h1") or another number; but the second end of
    # a scaled range ("1k-9k") is a number of its own.
    r"(?<![A-Za-z0-9_.])(?:(?<![A-Za-z]-)|(?<=\d[kKmMbB]-))"
    r"(?:USD ?|US\$|\$)?-?"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?P<suf>%|[kKmMbB](?![A-Za-z])| ?(?i:thousand|million|billion)\b)?"
)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}
_CUT_NOTE = re.compile(r"\.\.\.\[cut, \d+ chars\]$")  # added by the SQL runner, not data


@dataclass(frozen=True)
class Token:
    text: str  # exactly as written
    start: int
    end: int
    kind: str  # "number" or "date"
    mantissa: float = 0.0  # the written number, without currency, commas or suffix
    decimals: int = 0
    scale: float = 1.0
    percent: bool = False


@dataclass
class Evidence:
    numbers: set[float] = field(default_factory=set)
    dates: set[str] = field(default_factory=set)

    def add(self, value: Any) -> None:
        """Collect the data values (not keys) of anything a tool returned."""
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, int | float):
            self.numbers.add(float(value))
        elif isinstance(value, str):
            for tok in tokens(_CUT_NOTE.sub("", value)):
                if tok.kind == "date":
                    self.dates.add(tok.text[:10])
                    self.numbers.update(float(p) for p in tok.text[:10].split("-"))
                else:
                    self.numbers.add(tok.mantissa * tok.scale)
        elif isinstance(value, dict):
            for v in value.values():
                self.add(v)
        elif isinstance(value, list | tuple):
            for v in value:
                self.add(v)


def tokens(text: str) -> list[Token]:
    """Every number and ISO date in the text, with its position. List markers are skipped."""
    found = [Token(m.group(), m.start(), m.end(), "date") for m in _DATE.finditer(text)]
    taken = [(t.start, t.end) for t in found]
    taken += [(m.start(), m.end()) for m in _LIST_MARKER.finditer(text)]
    for m in _NUMBER.finditer(text):
        if any(s <= m.start() < e for s, e in taken):
            continue
        num, suf = m.group("num"), (m.group("suf") or "").strip().lower()
        digits = num.replace(",", "")
        plain = re.split(r"[eE]", digits)[0]  # "3e6" is 3,000,000, compared at whole precision
        found.append(
            Token(
                text=m.group(),
                start=m.start(),
                end=m.end(),
                kind="number",
                mantissa=float(digits),
                decimals=len(plain.split(".")[1]) if "." in plain and plain == digits else 0,
                scale=_SCALE.get(suf, 1.0),
                percent=suf == "%",
            )
        )
    return sorted(found, key=lambda t: t.start)


def _backed(tok: Token, ev: Evidence) -> bool:
    if tok.kind == "date":
        return tok.text[:10] in ev.dates
    candidates = {abs(y) for y in ev.numbers}
    if tok.percent:
        candidates |= {abs(y) * 100 for y in ev.numbers}
    return any(round(y / tok.scale, tok.decimals) == tok.mantissa for y in candidates)


def _evidence(sources: Evidence | list[Any]) -> Evidence:
    if isinstance(sources, Evidence):
        return sources
    ev = Evidence()
    ev.add(sources)
    return ev


def unbacked(text: str, sources: Evidence | list[Any]) -> tuple[list[Token], list[Token]]:
    """(all tokens, the unbacked ones)."""
    ev = _evidence(sources)
    toks = tokens(text)
    return toks, [t for t in toks if not _backed(t, ev)]


def check_grounding(text: str, sources: Evidence | list[Any]) -> dict[str, Any]:
    toks, bad = unbacked(text, sources)
    names = sorted({t.text for t in bad})
    return {"numbers_checked": len(toks), "ungrounded": names, "grounded": not names}


def mark_unverified(text: str, sources: Evidence | list[Any]) -> str:
    """Tag each unbacked number exactly where it stands (right to left keeps positions valid)."""
    _, bad = unbacked(text, sources)
    for tok in sorted(bad, key=lambda t: t.start, reverse=True):
        text = text[: tok.end] + " [unverified]" + text[tok.end :]
    return text


def grounding_sources(run: dict, proposals: list[dict], events: list[dict]) -> Evidence:
    ev = Evidence()
    ev.add(run["request"])
    ev.add([DEFAULT_LIMITS.max_price_change_pct, DEFAULT_LIMITS.max_restock_total])
    for e in events:
        if e["type"] != "tool_call":
            continue
        out = e["payload"].get("output") or {}
        if "result" in out:  # successful reads only; errors are not evidence
            result = out["result"]
            sql = e["payload"]["tool"] == "run_sql" and isinstance(result, dict)
            ev.add(result.get("rows", []) if sql else result)
        if "facts" in out:  # numbers the code computed about a proposal
            ev.add(out["facts"])
    for p in proposals:
        ev.add(p["args"])
    return ev
