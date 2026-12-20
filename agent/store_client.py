"""HTTP client for the mock store: retries 429s, returns typed errors for everything else.

Retry rules (why they differ by method):
- 429 is retried for every method: the store's rate limiter rejects the request before the
  handler runs, so nothing was applied and a retry cannot double-apply.
- Timeouts, connection errors and 5xx are retried only for GET. For a write the outcome is
  unknown (it may have been applied), so we do not resend blindly; the executor's read-back
  decides what actually happened.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import Any

import httpx

RetryHook = Callable[[str, str, int, float, str], None]  # method, path, attempt, wait_s, why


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

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        last = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            final = attempt == self._max_attempts
            try:
                resp = self._http.request(method, path, **kwargs)
            except httpx.TransportError as exc:
                last = f"{type(exc).__name__}: {exc}"
                if method != "GET" or final:
                    raise StoreError(0, f"{last} (write outcome unknown)") from exc
                self._retry(method, path, attempt, self._backoff(attempt, None), last)
                continue
            if resp.status_code == 429 or (resp.status_code >= 500 and method == "GET"):
                last = f"HTTP {resp.status_code}"
                if final:
                    break
                wait = self._backoff(attempt, resp.headers.get("Retry-After"))
                self._retry(method, path, attempt, wait, last)
                continue
            if resp.status_code >= 400:
                raise StoreError(resp.status_code, _detail(resp))
            return resp.json()
        raise StoreError(429 if last == "HTTP 429" else 0, f"gave up after {attempt} tries: {last}")

    # Reads
    def list_products(self, **params: Any) -> list[dict]:
        return self.request("GET", "/products", params=_clean(params))

    def get_product(self, product_id: str) -> dict:
        return self.request("GET", f"/products/{product_id}")

    def metrics(self, **params: Any) -> list[dict]:
        return self.request("GET", "/metrics", params=_clean(params))

    def change_history(self, **params: Any) -> list[dict]:
        return self.request("GET", "/change-history", params=_clean(params))

    def restock_orders(self, **params: Any) -> list[dict]:
        return self.request("GET", "/restock-orders", params=_clean(params))

    # Writes
    def set_price(self, product_id: str, price: float, reason: str) -> dict:
        body = {"price": price, "reason": reason}
        return self.request("PATCH", f"/products/{product_id}/price", json=body)

    def set_status(self, product_id: str, status: str, reason: str) -> dict:
        body = {"status": status, "reason": reason}
        return self.request("PATCH", f"/products/{product_id}/status", json=body)

    def create_restock(self, product_id: str, quantity: int, reason: str) -> dict:
        body = {"product_id": product_id, "quantity": quantity, "reason": reason}
        return self.request("POST", "/restock-orders", json=body)

    # Admin (evals only)
    def admin_reset(self) -> dict:
        return self.request("POST", "/admin/reset")

    def admin_faults(self, **faults: Any) -> dict:
        return self.request("POST", "/admin/faults", json=faults)


def _clean(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if v is not None}


def _detail(resp: httpx.Response) -> str:
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        detail = resp.text
    return str(detail)
