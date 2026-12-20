"""Store client + executor against the real mock store, in-process, with a fake clock."""

from __future__ import annotations

from fastapi.testclient import TestClient

from agent.executor import Executor
from agent.store_client import StoreClient, StoreError
from store_api.app import create_app
from store_api.models import FaultConfig


class FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def setup(rate_limit_every=0, silent="first_write", lag=0.0):
    t = FakeTime()
    app = create_app(
        FaultConfig(
            rate_limit_every=rate_limit_every, silent_price_fail_mode=silent, status_lag_seconds=lag
        ),
        clock=t.clock,
    )
    retries: list[tuple] = []
    client = StoreClient(TestClient(app), sleep=t.sleep, on_retry=lambda *a: retries.append(a))
    return client, Executor(client, sleep=t.sleep, clock=t.clock), t, retries


def test_429_is_retried_with_retry_after():
    client, _, t, retries = setup(rate_limit_every=2)
    for _ in range(4):
        assert client.get_product("SKU-001")["id"] == "SKU-001"
    assert retries, "expected at least one 429 retry"
    assert all(wait >= 1.0 for wait in t.slept)  # Retry-After: 1 is honoured


def test_validation_error_is_not_retried():
    client, _, _, retries = setup()
    try:
        client.create_restock("SKU-008", 9999, "too many")
    except StoreError as exc:
        assert exc.status == 422
        assert "supplier maximum" in exc.detail
    else:
        raise AssertionError("expected 422")
    assert retries == []


def test_silent_first_write_drop_is_caught_and_retried():
    _, ex, _, _ = setup(silent="first_write")
    r = ex.execute("update_price", {"product_id": "SKU-001", "price": 99.0, "reason": "revert"})
    assert r.outcome == "succeeded"
    assert r.attempts == 2
    assert r.readback["price"] == 99.0
    assert "read back 139.00" in r.steps[0]


def test_price_that_never_applies_is_reported_failed():
    _, ex, _, _ = setup(silent="always")
    r = ex.execute("update_price", {"product_id": "SKU-001", "price": 99.0, "reason": "revert"})
    assert r.outcome == "failed"
    assert r.attempts == 3
    assert r.readback["price"] == 139.0
    assert "still reads 139.00" in r.detail


def test_status_lag_is_polled_until_visible():
    _, ex, t, _ = setup(lag=2.0)
    r = ex.execute("update_status", {"product_id": "SKU-014", "status": "active", "reason": "x"})
    assert r.outcome == "succeeded"
    assert r.readback["status"] == "active"
    assert sum(t.slept) >= 2.0


def test_status_that_never_shows_up_is_not_reported_as_success():
    client, ex, _, _ = setup(lag=10.0)
    r = ex.execute("update_status", {"product_id": "SKU-014", "status": "active", "reason": "x"})
    assert r.outcome == "failed"
    assert "not verified" in r.detail
    assert client.get_product("SKU-014")["status"] == "hidden"


def test_restock_is_verified_in_order_list():
    _, ex, _, _ = setup()
    r = ex.execute(
        "create_restock_order", {"product_id": "SKU-008", "quantity": 178, "reason": "x"}
    )
    assert r.outcome == "succeeded"
    assert r.readback["total_cost"] == 178 * 28.0


def test_policy_runs_again_before_writing():
    client, ex, _, _ = setup(silent="off")
    # Approved at 139 -> 99 (-28.8%), but someone moved the price to 160 meanwhile:
    client.set_price("SKU-001", 160.0, "someone else")
    r = ex.execute("update_price", {"product_id": "SKU-001", "price": 99.0, "reason": "revert"})
    assert r.outcome == "failed"
    assert "policy re-check" in r.detail
    assert client.get_product("SKU-001")["price"] == 160.0


def test_everything_together_under_default_faults():
    _, ex, _, _ = setup(rate_limit_every=7, silent="first_write", lag=2.0)
    results = [
        ex.execute("update_price", {"product_id": "SKU-001", "price": 99.0, "reason": "r"}),
        ex.execute("update_status", {"product_id": "SKU-014", "status": "active", "reason": "r"}),
        ex.execute(
            "create_restock_order", {"product_id": "SKU-008", "quantity": 178, "reason": "r"}
        ),
    ]
    assert [r.outcome for r in results] == ["succeeded"] * 3
