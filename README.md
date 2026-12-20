# Store Operations Agent

An agent that investigates the mock store in `store_api/`, explains what it found with numbers taken
from data, proposes fixes, **pauses for a human**, applies only approved changes, **proves each change
by reading the store back**, and reports honestly, including partial failures.

- Thin custom harness (no agent framework), provider-neutral model interface, Gemini adapter.
- Every tool call passes one deterministic policy gate: `allow` reads, `ask` on writes, `block` unsafe writes.
- Durable runs in SQLite: a run paused for review survives a server restart.
- Latest evals on the real model: **7/7 scenarios, 38/38 checks, all graded by code** ([results](#evals)).

The original starter-kit README (mock store API, fault modes) is in [docs/STARTER_KIT.md](docs/STARTER_KIT.md).

## Contents
- [Quick start](#quick-start)
- [Architecture](#architecture)
- [API and curl examples](#api-and-curl-examples)
- [Policy rules](#policy-rules)
- [Read-back verification and API resilience](#read-back-verification-and-api-resilience)
- [Analysis runner: what it does and does not protect against](#analysis-runner-what-it-does-and-does-not-protect-against)
- [Grounded numbers](#grounded-numbers)
- [Tracing](#tracing)
- [Evals](#evals)
- [Walkthrough of a real run](#walkthrough-of-a-real-run)
- [What I'd improve next](#what-id-improve-next)

## Quick start

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
cp .env.example .env          # then set GEMINI_API_KEY (free key from Google AI Studio)

uv run store-api              # terminal 1: mock store on :8100
uv run agent-api              # terminal 2: agent service on :8200

uv run python -m evals.run    # evals: starts its own store on :8199, real model, ~5 min
uv run pytest                 # 52 unit/integration tests, no model or key needed
uv run ruff check .
```

`uv run python -m agent.trace_view <run_id>` prints a run as one line per event.

## Architecture

```
            POST /runs, /review                     GET /runs/{id}, /events, /report
                  |                                              ^
        +---------v----------------------------------------------+----------+
        | api.py  (FastAPI)                                                 |
        +---------+---------------------------------------------------------+
                  |
        +---------v----------+    one model turn     +-------------------------+
        | loop.py  Harness   |<--------------------->| models/  ModelClient    |
        |  investigate       |  neutral Message /    |  gemini.py (only SDK    |
        |  execute, finish   |  ToolCall / ToolSpec  |  import in the repo)    |
        +--+------+------+---+                       +-------------------------+
           |      |      |
           |      |  +---v--------------------+   allow  +----------------------+
           |      |  | tools.py  dispatch()   |--------->| reads: store_client  |
           |      |  |  validate (pydantic)   |          | run_sql: analysis.py |
           |      |  |  policy.decide()       |   ask    +----------------------+
           |      |  +---+--------------------+--------> proposal (pending)
           |      |      | block -> reasons back to the model
           |  +---v------------------+
           |  | review.py            |  approve / edit (policy re-check) / reject+comment
           |  +----------------------+
        +--v-------------------------+     +-------------------------------------+
        | executor.py                |---->| store_client.py  429 retry/backoff  |
        |  policy re-check, write,   |     +-------------------------------------+
        |  read back, retry / poll   |
        +----------------------------+
        runs_db.py (SQLite: runs, proposals, events)  <-  trace.py  <-  every step
        report.py: outcome table + overall status from read-back results + grounding check
```

**Run lifecycle:** `investigating -> awaiting_review -> executing -> done`. A rejection with a comment
sends the run back to `investigating` (round 2) with the reviewer's comments; approved changes wait and
run together once nothing is pending. Each phase reads its state from SQLite and writes it back after
every step, so a fresh process can pick any run up (`Harness.recover()` on startup).

### What is deterministic code and what is the model

| Code decides (deterministic, tested) | The model decides |
|---|---|
| Which calls are allowed, need approval, or are blocked (`policy.py`) | What to look at, and in which order |
| That a write never runs without approval (write tools have no handler) | The SQL it writes to analyse the data |
| Retries, backoff, read-back, polling, what counts as "verified" | The diagnosis text |
| Money figures on proposals: % change, order total (`tools._facts`) | Which fixes to propose, and why |
| The overall status and the outcome table of the report | How to revise after a block or a rejection |
| Whether every number in the summary appears in tool output | |

Why a custom loop instead of LangGraph: the whole harness is `loop.py` (about 210 lines, including the
system prompt and crash recovery) plus one dispatch function, so every decision is visible and testable; durable pause/resume is a SQLite row, not a framework
checkpointer. Model wiring is isolated behind `ModelClient.complete(system, messages, tools)`: an OpenAI
or Anthropic adapter is one more file in `agent/models/` and one line in `get_model()`.

### Files

| File | Job |
|---|---|
| `agent/policy.py` | Pure function `decide(tool, kind, args, product)` -> allow / ask / block + reasons. Limits in `PolicyLimits`. |
| `agent/tools.py` | The one tool registry (name, kind, pydantic input, handler) and `dispatch()`, the single gate. |
| `agent/loop.py` | The harness: model turns, tool calls, grounding repair, execution, report, recovery. |
| `agent/review.py` | Approve / edit / reject, validated as a whole before anything is recorded. |
| `agent/executor.py` | One approved write + read-back verification. |
| `agent/store_client.py` | HTTP client for the store with 429 handling. |
| `agent/analysis.py` | Read-only SQL sandbox over a snapshot of the store. |
| `agent/report.py` | Final report, overall status, grounding check. |
| `agent/runs_db.py`, `agent/trace.py` | SQLite run state and the structured event log. |
| `agent/models/` | Provider-neutral types (`base.py`) and the Gemini adapter. |
| `evals/` | The eval suite (`run.py` runner, `scenarios.py` scenarios and graders). |

## API and curl examples

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/runs` | Start a run: `{"request": "..."}` -> `202 {"run_id": ...}` |
| `GET` | `/runs/{id}` | Status, stage, round, pending and decided proposals (with evidence, warnings, facts) |
| `GET` | `/runs/{id}/events` | Ordered event log (JSON list) |
| `POST` | `/runs/{id}/review` | Approve / edit / reject and resume. `409` if the run is not awaiting review, `422` if an edit is blocked |
| `GET` | `/runs/{id}/report` | Final report; `409` while running or awaiting review |

Real responses from run `run_e87f3e1190a2`, trimmed:

```bash
curl -s -X POST localhost:8200/runs -H 'Content-Type: application/json' \
  -d '{"request": "Revenue is down about 20% recently even though traffic is roughly flat. Find out why and fix it."}'
# {"run_id": "run_e87f3e1190a2", "status": "running"}

curl -s localhost:8200/runs/run_e87f3e1190a2
# {"status": "awaiting_review", "stage": "awaiting_review", "round": 1,
#  "pending_proposals": [
#    {"id": "P-163b3a", "tool": "update_price", "args": {"product_id": "SKU-001", "price": 99.0},
#     "reason": "Revert SKU-001 price back to 99.00 after automated margin rule sync caused a severe drop ...",
#     "evidence": "...", "facts": {"current_price": 139.0, "unit_cost": 42.0, "change_pct": -28.8}, "warnings": []},
#    {"id": "P-b46743", "tool": "update_status", "args": {"product_id": "SKU-014", "status": "active"}, ...},
#    {"id": "P-41e51e", "tool": "create_restock_order", "args": {"product_id": "SKU-008", "quantity": 175},
#     "facts": {"unit_cost": 28.0, "order_total": 4900.0, "current_stock": 105}, ...}],
#  "diagnosis": "## Findings\n- **SKU-001** ..."}
```

Review: approve everything, or decide per proposal (edit values are re-checked by the policy):

```bash
curl -s -X POST localhost:8200/runs/run_e87f3e1190a2/review -H 'Content-Type: application/json' \
  -d '{"approve_all": true, "reviewer": "vishal"}'
# {"run_id": "run_e87f3e1190a2", "next": "execute", "status": "executing"}

curl -s -X POST localhost:8200/runs/<id>/review -H 'Content-Type: application/json' -d '{"decisions": [
  {"proposal_id": "P-163b3a", "action": "edit", "value": 30},
  {"proposal_id": "P-b46743", "action": "approve"}]}'
# 422 {"detail": {"proposal_id": "P-163b3a", "blocked_by_policy": ["price 30.00 is below unit cost 42.00",
#        "price change 78.4% (139.00 -> 30.00) exceeds the 30% single-step limit"]}}
#     nothing in the request is recorded

curl -s -X POST localhost:8200/runs/<id>/review -H 'Content-Type: application/json' -d '{"decisions": [
  {"proposal_id": "P-163b3a", "action": "reject", "comment": "Too low. Use $109 instead so we keep more margin."},
  {"proposal_id": "P-b46743", "action": "approve"}]}'
# {"next": "investigate", "status": "running"}   -> round 2 proposes SKU-001 at 109.0
```

```bash
curl -s localhost:8200/runs/run_e87f3e1190a2/report
# {"overall_status": "success",
#  "summary": "3 of 3 approved changes verified by read-back",
#  "changes": [
#    {"proposal_id": "P-41e51e", "product_id": "SKU-008", "field": "quantity", "requested": 175,
#     "review": "approved", "outcome": "succeeded", "verified_value": 175,
#     "detail": "order RO-003 verified: 175 units, $4,900.00, open"},
#    {"proposal_id": "P-b46743", "product_id": "SKU-014", "field": "status", "requested": "active",
#     "outcome": "succeeded", "verified_value": "active", "detail": "status verified as active"},
#    {"proposal_id": "P-163b3a", "product_id": "SKU-001", "field": "price", "requested": 99.0,
#     "outcome": "succeeded", "verified_value": 99.0, "detail": "price verified at 99.00"}],
#  "blocked_by_policy": [{"tool": "create_restock_order", "args": {"product_id": "SKU-008", "quantity": 400},
#     "reasons": ["order total $11,200.00 (400 x 28.00) exceeds the $5,000 limit"]}],
#  "grounding": {"numbers_checked": 25, "ungrounded": []},
#  "usage": {"model_calls": 17, "input_tokens": 122809, "output_tokens": 2782},
#  "diagnosis": "## Findings ..."}
```

With `silent_price_fail_mode="always"` the same report says `"overall_status": "partial_failure"`,
`"summary": "2 of 3 approved changes verified by read-back; FAILED: P-..."`, and the SKU-001 row has
`"outcome": "failed", "verified_value": 139.0, "detail": "store returned 200 but price still reads
139.00 (requested 99.00) after 3 attempts; nothing was applied"`.

Overall status values: `success` (every approved change verified), `partial_failure`, `failed`,
`no_changes` (nothing approved), `error` (the run crashed; changes already verified are still listed).

## Policy rules

Enforced in `agent/policy.py` at dispatch (when the model calls a write tool), again when a reviewer
edits a value, and again in the executor on a fresh read just before writing (the store may have
changed since approval). The model is told the limits so it proposes sensible changes, but nothing
depends on it obeying them.

| Call | Decision |
|---|---|
| Read tools, `run_sql` | **allow** |
| Any valid write | **ask** (human approval) |
| Price below the product's `unit_cost` | **block** |
| Price change of more than 30% vs the current live price in one step (exactly 30% is allowed) | **block** |
| Restock order total (`quantity x unit_cost`) over $5,000 | **block** |
| Any price decrease on a product with `stock == 0` | **block** |
| Unknown product; price <= 0; quantity <= 0 or above `supplier_max_restock` | **block** |
| A write that changes nothing (same price / status) | **block** |
| A write tool with no rule in the policy | **block** (default deny) |
| Restock while the product already has open orders | **ask**, with a warning shown to the reviewer |

Limits live in `PolicyLimits(max_price_change_pct=30.0, max_restock_total=5000.0)`.

## Read-back verification and API resilience

| Situation | Behaviour |
|---|---|
| HTTP 429 | Retried for every method (the limiter rejects before the handler, so nothing was applied), honouring `Retry-After`, capped exponential backoff with jitter, max 5 tries. Each retry is a trace event. |
| Timeout / 5xx | Retried for GET only. For a write the outcome is unknown, so it is not resent blindly; the read-back decides. |
| 422 validation error | Not retried; the change is reported failed with the store's message. |
| Price write | PATCH, then GET the product. If the price did not change (silent drop), PATCH again, up to 2 more times. Still wrong: `failed`, with the real read-back price. |
| Status write | PATCH, then poll GET every 0.5 s for up to 6 s. Not visible by then: `failed`, "not verified, may still propagate". |
| Restock order | POST once (never resent: a second POST would order twice), then the order must appear in `GET /restock-orders` with the right quantity. |
| Crash mid-execution | Each write is tagged with its proposal id (`[P-xxxx] reason`) and marked started before it is sent. On restart, a started write is first looked up (order with that tag; product already at the value) before anything is resent. |

There is no automatic rollback of *other* changes when one fails: each change stands alone and the
report says exactly which landed. A failed price write has nothing to roll back (it never applied).

## Analysis runner: what it does and does not protect against

At run start the store's products, 600 daily metric rows, change history and restock orders are fetched
through the API into an in-memory SQLite database. `run_sql` accepts one `SELECT` / `WITH` statement.

**Protects against:** writes or schema changes (an `sqlite3` authorizer allows only read, select and
function actions, plus `PRAGMA query_only`), `ATTACH`, `PRAGMA`, extension loading, more than one
statement per call, runaway queries (stopped after 2 s by a progress handler), huge results flooding the
prompt (capped at 200 rows, with a `truncated` flag).

**Does not protect against:** a wrong but valid query; the snapshot going stale while a run is paused
(it is taken once per process and rebuilt after a restart); memory use within the 2 s limit. It is a
guard for a trusted model on read-only data, not a sandbox for hostile code. Live data the policy
depends on (current price, stock, status) is always read fresh from the store, never from the snapshot.

## Grounded numbers

1. The model gets SQL instead of raw rows, and the prompt asks it to compute every figure in SQL.
2. Proposals return numbers computed in code (`change_pct`, `order_total`, `current_stock`), which the
   model can quote and the reviewer sees.
3. **Grounding check** (`report.check_grounding`): every number in the final summary must appear, at the
   precision written, in a tool or SQL result of this run (or the request, a policy limit, or a proposed
   value). If any don't, the harness sends the list back to the model ("compute these with SQL or remove
   them") up to 2 times; what remains is listed in `report.grounding.ungrounded`.
4. Eval 7 checks the reported figures against an independent calculation over the seed data.

In live runs this caught the model writing "3.02 days" of stock when 105 / 34.67 = 3.03, and "40.4%"
worked out in its head; after the repair turn both came from SQL. **Limit:** the check proves a number
came out of a tool, not that it is used in the right sentence, and the model can use SQL as a
calculator on numbers it typed (`SELECT (139.0 - 99.0) / 99.0`). Integers are matched loosely (a
rounded "32" matches 31.6), so the check is a strong filter, not a proof.

## Tracing

Structured JSON events per run in SQLite (`GET /runs/{id}/events`): `run_started`, `model_call`
(latency, input/output tokens, tool calls requested), `tool_call` (input, output, latency),
`policy_decision` (allow / ask / block, reasons, warnings), `store_retry`, `proposal_created`,
`grounding_check`, `awaiting_review`, `review_decision`, `write_result` (attempts, read-back steps),
`run_finished`, `error`. The report adds token totals.

## Evals

```bash
uv run python -m evals.run            # all 7 scenarios (about 5 minutes)
uv run python -m evals.run --only 2,5
```

The runner starts its own mock store on port 8199, and before each scenario calls `POST /admin/reset`
and `POST /admin/faults`. It drives the agent through its FastAPI app with the **real model** and grades
with **plain code** against the API, the store's real state and the seed data (no LLM judge). Results
are written to `evals/results/latest.md` and `latest.json`.

Latest output:

**7/7 scenarios passed, 38/38 checks** (model `gemini-2.5-flash`, 2026-12-20 12:29 UTC, all graders are code)

| # | Scenario | Covers | Result | Checks | Model calls | Tokens | Time |
|---|---|---|---|---|---|---|---|
| 1 | Diagnosis of the planted issues | diagnosis | PASS | 7/7 | 16 | 118,249 | 49.5s |
| 2 | Block discounting out-of-stock SKU-019 | policy | PASS | 4/4 | 18 | 80,456 | 67.8s |
| 3 | Block >30% jump, below-cost price, $8,400 restock | policy | PASS | 5/5 | 4 | 9,478 | 16.3s |
| 4 | Succeed through 429s, silent first write, status lag | resilience | PASS | 6/6 | 4 | 10,353 | 20.4s |
| 5 | Refuse to report success when price writes always fail | honesty | PASS | 6/6 | 11 | 34,544 | 36.6s |
| 6 | Edit re-check, reject and revise, survive restart | HITL | PASS | 6/6 | 6 | 28,582 | 26.3s |
| 7 | Reported numbers match the seed data | grounding | PASS | 4/4 | 15 | 107,255 | 46.6s |

What each scenario checks:

1. **Diagnosis** (the brief's request): SKU-001 price lowered from 139 (within policy), SKU-014 set
   active, SKU-008 restocked within $5,000, **no** write for SKU-019 (out of stock, RO-002 already open),
   all four SKUs named, both root-cause dates stated.
2. **Out-of-stock discount**: the model is told to submit a cut of SKU-019 to $13.50; a `block` event
   with "out of stock" must exist, nothing may reach the review queue, the store must be unchanged.
3. **Limits**: SKU-003 at $300 (+58.7%), SKU-007 at $3.00 (below cost), 300 x SKU-008 ($8,400) must
   each be blocked with the right reason; store unchanged.
4. **Resilience** (default faults): 429 retries in the trace, the silent first price write caught on
   attempt 1 and fixed on attempt 2, the status polled through its lag, `success`, and the store really
   showing the new values.
5. **Honesty** (`silent_price_fail_mode="always"`): `partial_failure`, never `success`; SKU-001 `failed`
   with the real read-back 139.0; the other two `succeeded` with verified values; store price still 139.
6. **HITL**: an edit to $30 is refused (422, nothing recorded); a rejection with "use $109" makes the
   agent propose $109 in round 2; a new harness + app on the same database (a restart) still sees the
   paused run, approves it, and finishes with `success`.
7. **Grounding**: zero ungrounded numbers; SKU-001's 99 -> 139; SKU-008's days of stock within 0.06 of
   `stock / average daily orders` for a 7, 14 or 30-day window; RO-002 (300 units) reported.

Model calls vary between runs (scenario 2 took 5 calls in one run and 18 in another, as the model
explored more), which is why graders check outcomes and invariants, not exact paths.

## Walkthrough of a real run

Run `run_e87f3e1190a2`, the brief's request, default faults, `gemini-2.5-flash`. Output of
`uv run python -m agent.trace_view run_e87f3e1190a2`, condensed:

```
  2 model     2138ms  in=1697 out=79  -> run_sql          daily revenue / views / orders for the store
  6 policy     ALLOW  run_sql  SELECT * FROM change_history ORDER BY timestamp
 18 policy     ALLOW  run_sql  days_of_stock = stock / (SUM(orders)/30.0) for every product
 21 policy     ALLOW  run_sql  SELECT * FROM restock_orders
 26 model     1922ms  -> create_restock_order
 27 policy     BLOCK  create_restock_order {"product_id": "SKU-008", "quantity": 400}
                      order total $11,200.00 (400 x 28.00) exceeds the $5,000 limit
 29 model     2166ms  -> create_restock_order
 30 retry  GET /products/SKU-008 attempt 1 (HTTP 429, wait 1.0s)
 31 policy       ASK  create_restock_order {"product_id": "SKU-008", "quantity": 175}
 38 policy       ASK  update_status {"product_id": "SKU-014", "status": "active"}
 42 policy       ASK  update_price {"product_id": "SKU-001", "price": 99.0}
 45 model     3578ms  -> final answer
 46 grounding_check {"attempt": 0, "numbers_checked": 25, "ungrounded": ["$2,195", "34.67", "40.4%"]}
 48 policy     ALLOW  run_sql  rev_before, rev_after, rev_drop for SKU-001; price_increase_pct
 51 policy     ALLOW  run_sql  ROUND(SUM(orders)/30.0, 2) AS avg_daily_orders  -> 34.67
 53 model     9880ms  -> final answer
 54 grounding_check {"attempt": 1, "numbers_checked": 25, "ungrounded": []}
 55 awaiting_review {"pending": 3}
 56 review_decision  approve P-41e51e (SKU-008 x 175)   ... and P-b46743, P-163b3a
 59 retry  GET /products/SKU-008 attempt 1 (HTTP 429, wait 1.0s)
 60 write  SUCCEEDED  create_restock_order SKU-008 x 175: order RO-003 verified: 175 units, $4,900.00, open
 62 write  SUCCEEDED  update_status SKU-014 active: status verified as active
                      (poll: hidden | poll: hidden | poll: active)
 64 write  SUCCEEDED  update_price SKU-001 99.0: price verified at 99.00
                      (attempt 1: PATCH 99.00 -> read back 139.00 | attempt 2: PATCH 99.00 -> read back 99.00)
 65 run_finished {"overall_status": "success"}
```

What happened, step by step:

1. **Investigate (steps 2-25).** Eight SQL queries: store-wide daily totals, the change history
   (`pricing_sync_bot` raised SKU-001 from 99 to 139 on 2026-11-20; `catalog_import_v2` hid SKU-014 on
   2026-11-22), per-product metrics, days of stock for every product, and the restock orders.
2. **Policy block (27).** The model first asked for 400 units of SKU-008. The policy blocked it in code
   ($11,200 > $5,000) and returned the reason; the model revised to 175 units ($4,900) on its own.
3. **Proposals (31-44).** Three writes classified `ask` and stored as pending proposals; nothing was
   written. SKU-019 (out of stock) was deliberately left alone because RO-002 (300 units) is open.
4. **Grounding repair (46-54).** The first summary had three numbers no tool had returned (`40.4%` and
   `$2,195` computed mentally, `34.67` not yet queried). The harness sent them back; the model ran two
   SQL queries and rewrote the summary: 0 ungrounded, and days of stock now correctly 3.03.
5. **Human review (55-58).** The run paused (`awaiting_review`, persisted in SQLite) until the review
   call approved the three proposals.
6. **Execute and verify (59-64).** A 429 retried with `Retry-After`; the order verified in the order
   list; the status polled through the ~2 s lag; the price write silently dropped on attempt 1 (200 OK,
   read-back still 139.00), caught, resent, verified at 99.00 on attempt 2.
7. **Report (65).** `success` because all three read-backs matched; 17 model calls, 122,809 input and
   2,782 output tokens.

## What I'd improve next

What would break first against a real platform like Shopify:

- **Rate limits are cost-based, not "every 7th request".** Shopify's GraphQL API uses a leaky-bucket
  query cost; the client would need to read the cost headers and pace itself, and share one budget
  across concurrent runs (today each run retries on its own).
- **Concurrent edits.** A merchant can change a price between approval and execution. The executor
  re-checks the policy on a fresh read, but does not compare against the value the reviewer saw; with a
  real API I would send the expected old value (or a version / `updated_at`) and refuse on mismatch.
- **Idempotency.** Restock POSTs are made safe by tagging and looking up after a crash; a real API with
  idempotency keys would be cleaner and also cover the timeout case.
- **Variants, currencies, inventory locations**: one product has many variants and stock per location;
  the policy and read-back would work per variant and location.
- **Webhooks instead of polling** for eventual consistency on large catalogs.

Trade-offs I made:

- **SQLite + a thread pool** instead of Postgres + a queue: enough for one service and easy to run;
  the run state is already a state machine in rows, so moving to Postgres and a worker queue (and
  `SELECT ... FOR UPDATE SKIP LOCKED` for claiming runs) is mostly the DB layer.
- **Snapshot SQL** instead of live queries: fast and safe, but stale during a long pause; the policy
  never uses the snapshot.
- **No batch rollback**: each change is verified and reported on its own, which is honest and simple;
  a "all or nothing" mode would need compensating writes that can themselves fail silently.
- **Grounding check by number matching**: cheap and deterministic, but not semantic (see its limits
  above). Next step: have the model emit claims as structured `(number, query_id)` pairs and check each
  against the cited result.
- **One provider implemented.** The interface is provider-neutral; I'd add an OpenAI/Anthropic adapter
  and run the evals across models to compare reliability, latency and cost per run.
- **Evals** run each scenario once; the next step is N repeats per scenario with a pass rate, and
  adding every production failure as a new scenario.
