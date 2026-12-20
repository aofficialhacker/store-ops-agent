"""HTTP client for the mock store: retries 429s, returns typed errors for everything else.

Retry rules (why they differ by method):
- 429 is retried for every method: the store's rate limiter rejects the request before the
  handler runs, so nothing was applied and a retry cannot double-apply. For a write, the
  caller's `before_retry` check runs right before each resend (the executor re-reads the
  product and re-runs the policy there, and raises to abort if the store changed meanwhile).
- Timeouts, connection errors and 5xx are retried only for GET. For a write the outcome is
  unknown (it may have been applied), so we do not resend blindly; the executor's read-back
  decides what actually happened. An unreadable response body is treated the same way.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import Any

import httpx

RetryHook = Callable[[str, str, int, float, str], None]  # method, path, attempt, wait_s, why
Retry = Callable[[], None] | None  # a write's check before an automatic resend


class StoreError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}" if status else detail)
        self.status = status
        self.detail = detail


class StoreClient:
    def __init__(
        self,
        http: httpx.Client,
        max_attempts: int = 5,
        base_backoff: float = 0.5,
        max_backoff: float = 8.0,
        sleep: Callable[[float], None] = time.sleep,
        on_retry: RetryHook | None = None,
    ) -> None:
        self._http = http
        self._max_attempts = max_attempts
        self._base = base_backoff
        self._cap = max_backoff
        self._sleep = sleep
        self.on_retry = on_retry

    @classmethod
    def connect(cls, base_url: str, **kwargs: Any) -> StoreClient:
        return cls(httpx.Client(base_url=base_url, timeout=10.0), **kwargs)

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        exp = min(self._cap, self._base * 2 ** (attempt - 1)) * (1 + random.random() * 0.2)
        if retry_after and retry_after.replace(".", "", 1).isdigit():
            return max(float(retry_after), exp)
        return exp

    def _retry(self, method: str, path: str, attempt: int, wait: float, why: str) -> None:
        if self.on_retry:
            self.on_retry(method, path, attempt, wait, why)
        self._sleep(wait)

    def request(
        self,
        method: str,
        path: str,
        before_retry: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> Any:
        last = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            retry_after = None
            try:
                resp = self._http.request(method, path, **kwargs)
                if resp.status_code == 429 or (resp.status_code >= 500 and method == "GET"):
                    last, retry_after = f"HTTP {resp.status_code}", resp.headers.get("Retry-After")
                else:
                    return _body(resp)  # raises StoreError on 4xx/5xx or an unreadable body
            except (httpx.TransportError, httpx.DecodingError) as exc:
                last = f"{type(exc).__name__}: {exc}"
                if method != "GET":
                    raise StoreError(0, f"{last} (write outcome unknown)") from exc
            except StoreError as exc:
                if method != "GET" or exc.status != 0:  # only an unreadable read is retried
                    raise
                last = str(exc)
            if attempt == self._max_attempts:
                break
            self._retry(method, path, attempt, self._backoff(attempt, retry_after), last)
            if before_retry is not None and method != "GET":
                before_retry()  # may raise to abort the resend of a write
        raise StoreError(429 if last == "HTTP 429" else 0, f"gave up after {attempt} tries: {last}")

    # Reads (each checks the shape it relies on: an odd answer is an error, not a crash later)
    def list_products(self, **params: Any) -> list[dict]:
        return _shape(self.request("GET", "/products", params=_clean(params)), list)

    def get_product(self, product_id: str) -> dict:
        data = self.request("GET", f"/products/{product_id}")
        return _shape(data, dict, "id", "price", "unit_cost", "stock", "status")

    def metrics(self, **params: Any) -> list[dict]:
        return _shape(self.request("GET", "/metrics", params=_clean(params)), list)

    def change_history(self, **params: Any) -> list[dict]:
        return _shape(self.request("GET", "/change-history", params=_clean(params)), list)

    def restock_orders(self, **params: Any) -> list[dict]:
        return _shape(self.request("GET", "/restock-orders", params=_clean(params)), list)

    # Writes (before_retry: see the module docstring)
    def set_price(
        self, product_id: str, price: float, reason: str, before_retry: Retry = None
    ) -> dict:
        body = {"price": price, "reason": reason}
        path = f"/products/{product_id}/price"
        return self.request("PATCH", path, before_retry=before_retry, json=body)

    def set_status(
        self, product_id: str, status: str, reason: str, before_retry: Retry = None
    ) -> dict:
        body = {"status": status, "reason": reason}
        path = f"/products/{product_id}/status"
        return self.request("PATCH", path, before_retry=before_retry, json=body)

    def create_restock(
        self, product_id: str, quantity: int, reason: str, before_retry: Retry = None
    ) -> dict:
        body = {"product_id": product_id, "quantity": quantity, "reason": reason}
        data = self.request("POST", "/restock-orders", before_retry=before_retry, json=body)
        return _shape(data, dict, "id")  # no id: the outcome is unknown, the caller looks it up

    # Admin (evals only)
    def admin_reset(self) -> dict:
        return self.request("POST", "/admin/reset")

    def admin_faults(self, **faults: Any) -> dict:
        return self.request("POST", "/admin/faults", json=faults)


def _body(resp: httpx.Response) -> Any:
    if resp.status_code >= 400:
        raise StoreError(resp.status_code, _detail(resp))
    try:
        return resp.json()
    except ValueError as exc:  # e.g. an empty 200: for a write, the outcome is unknown
        raise StoreError(0, f"unreadable response body (HTTP {resp.status_code})") from exc


def _clean(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if v is not None}


def _shape(data: Any, kind: type, *keys: str) -> Any:
    if not isinstance(data, kind) or (keys and not all(k in data for k in keys)):
        raise StoreError(0, f"unexpected response shape (wanted {kind.__name__} with {keys})")
    return data


def _detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        return resp.text
    return str(data.get("detail", data)) if isinstance(data, dict) else str(data)
