# Store Operations Starter Kit

Deterministic mock e-commerce API and take-home starter kit for **Express Analytics** Agentic Systems roles.

Use this service as the target store for your agent so you can spend your time on what matters: agent architecture, deterministic policy hooks, human-in-the-loop approvals, read-back verification, tracing, and evals.

## Assignments

Pick the brief for the role you are applying to:

- **AI Engineer - Agentic Systems (1-3 Years):** [ASSIGNMENT.md](./ASSIGNMENT.md)
- **AI Engineering Intern - Agentic Systems:** [ASSIGNMENT_INTERN.md](./ASSIGNMENT_INTERN.md)

## Quick Start

Requires Python 3.11+.

```bash
git clone https://github.com/ExpressAnalytics/store-ops-starter-kit.git
cd store-ops-starter-kit

# With uv (recommended)
uv sync --extra dev
uv run store-api
```

Or with `pip`:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
store-api
```

The API starts on `http://127.0.0.1:8100` (override with `STORE_API_PORT`). Interactive OpenAPI docs live at `http://127.0.0.1:8100/docs`.

Quick smoke check in a second terminal:

```bash
curl -s http://127.0.0.1:8100/health
curl -s "http://127.0.0.1:8100/products?category=audio" | head -c 300
```

Run the starter kit's own checks:

```bash
uv run pytest
uv run ruff check .
```

## What Is Inside the Mock Store

- **Deterministic seed data:** 3 categories (`audio`, `home_office`, `accessories`), 20 products (`SKU-001` through `SKU-020`), 30 days of daily metrics (`2026-11-01` to `2026-11-30`), price/status change history, and restock orders.
- **Planted operational issues:** Store-wide daily revenue drops ~20% in the final 10 days while overall page views stay roughly flat. Your agent must diagnose the causes from the data and history, not guess.
- **Realistic API failure modes:** Rate limits, validation errors, silent write failures, and eventual consistency lag are enabled by default so your agent is tested against how real commerce and ad platforms behave.

## API Reference

### Read Endpoints

| Method | Path | Query Params | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | | Health check (never rate-limited). |
| `GET` | `/products` | `category`, `status` | List products with current price, unit cost, stock, status, and supplier max restock. |
| `GET` | `/products/{product_id}` | | Fetch a single product. Returns `404` for unknown IDs. |
| `GET` | `/metrics` | `product_id`, `category`, `start_date`, `end_date` | Daily `page_views`, `add_to_carts`, `orders`, and `revenue` (inclusive ISO `YYYY-MM-DD` filters). |
| `GET` | `/change-history` | `product_id`, `since` | Price and status audit log (`actor`, `field`, `old_value`, `new_value`, `timestamp`, `note`). |
| `GET` | `/restock-orders` | `product_id`, `status` | Existing restock orders (`open`, `received`, `cancelled`). |

### Write Endpoints

| Method | Path | JSON Body | Purpose |
| :--- | :--- | :--- | :--- |
| `PATCH` | `/products/{product_id}/price` | `{"price": float, "reason": str}` | Update product price (`422` if `<= 0`). |
| `PATCH` | `/products/{product_id}/status` | `{"status": "active" \| "hidden", "reason": str}` | Show or hide a product in the catalog. |
| `POST` | `/restock-orders` | `{"product_id": str, "quantity": int, "reason": str}` | Place a restock order (`422` if `<= 0` or above `supplier_max_restock`). |

### Failure Modes

1. **HTTP 429 rate limiting:** Every 7th store API request returns `429 Too Many Requests` with `Retry-After: 1`.
2. **Validation errors (`422`):** Rejected immediately with a descriptive `detail` message.
3. **Silent price write failure:** In default `first_write` mode, the first `PATCH /products/{id}/price` for any SKU returns `200 OK` (`{"accepted": true}`) without changing the stored price. Reading the product back reveals the mismatch; retrying applies the update.
4. **Eventual consistency lag:** `PATCH /products/{id}/status` returns `200 OK`, and the new status appears on reads after ~2 seconds.

### Admin & Eval Controls

Admin routes are exempt from rate limiting so automated evals stay fast and repeatable:

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/admin/reset` | Restore the initial seed catalog, metrics, history, restock orders, and fault counters. |
| `GET` | `/admin/faults` | Inspect active fault settings. |
| `POST` | `/admin/faults` | Override fault settings at runtime (partial JSON body). |

Example: force unrecoverable silent write failures in a failure-path eval, then reset:

```bash
curl -s -X POST http://127.0.0.1:8100/admin/reset
curl -s -X POST http://127.0.0.1:8100/admin/faults \
  -H "Content-Type: application/json" \
  -d '{"silent_price_fail_mode": "always", "status_lag_seconds": 0.2}'
```

Environment variables (defaults applied on startup and on `/admin/reset`):

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `STORE_API_PORT` | `8100` | Local listen port for `store-api`. |
| `STORE_RATE_LIMIT_EVERY` | `7` | Return `429` every Nth store request (`0` disables). |
| `STORE_SILENT_PRICE_FAIL_MODE` | `first_write` | One of `first_write`, `always`, `off`. |
| `STORE_STATUS_LAG_SECONDS` | `2.0` | Propagation delay for status updates (`0` applies immediately). |

## Repository Layout

| Path | Role |
| :--- | :--- |
| `store_api/app.py` | FastAPI server, middleware, and `StoreBackend` state manager. |
| `store_api/seed.py` | Deterministic catalog, 30-day metrics, change history, and restock orders. |
| `store_api/faults.py` | Rate-limit counter, silent-write fault state, and delayed status queue. |
| `store_api/models.py` | Pydantic request/response schemas and fault configuration. |
| `tests/test_store_api.py` | Automated tests verifying seed math, planted issues, and all fault modes. |
| `ASSIGNMENT.md` | Take-home brief for AI Engineer - Agentic Systems (1-3 Years). |
| `ASSIGNMENT_INTERN.md` | Take-home brief for AI Engineering Intern - Agentic Systems. |
