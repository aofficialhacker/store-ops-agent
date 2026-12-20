from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent.analysis import SqlError, SqlSandbox
from agent.store_client import StoreClient
from store_api.app import create_app
from store_api.models import FaultConfig


@pytest.fixture(scope="module")
def sandbox() -> SqlSandbox:
    app = create_app(FaultConfig(rate_limit_every=0, status_lag_seconds=0))
    return SqlSandbox.from_store(StoreClient(TestClient(app)))


def test_snapshot_holds_all_store_data(sandbox):
    counts = sandbox.run(
        "SELECT (SELECT count(*) FROM products), (SELECT count(*) FROM daily_metrics), "
        "(SELECT count(*) FROM change_history), (SELECT count(*) FROM restock_orders)"
    )
    assert counts["rows"] == [[20, 600, 4, 2]]


def test_aggregate_matches_the_seed_story(sandbox):
    out = sandbox.run(
        """
        WITH daily AS (
          SELECT date, sum(revenue) AS rev, sum(page_views) AS views
          FROM daily_metrics GROUP BY date
        )
        SELECT round(avg(CASE WHEN date <= '2026-11-19' THEN rev END), 2) AS base_rev,
               round(avg(CASE WHEN date >= '2026-11-21' THEN rev END), 2) AS recent_rev
        FROM daily
        """
    )
    base, recent = out["rows"][0]
    assert 0.17 <= (base - recent) / base <= 0.28


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM products",
        "UPDATE products SET price = 1",
        "DROP TABLE products",
        "INSERT INTO products (id) VALUES ('x')",
        "ATTACH DATABASE 'evil.db' AS evil",
        "PRAGMA query_only = OFF",
        "SELECT 1; DELETE FROM products",
        "",
    ],
)
def test_anything_but_one_read_is_refused(sandbox, sql):
    with pytest.raises(SqlError):
        sandbox.run(sql)
    assert sandbox.run("SELECT count(*) FROM products")["rows"] == [[20]]


def test_cte_disguised_write_is_refused(sandbox):
    with pytest.raises(SqlError):
        sandbox.run("WITH x AS (SELECT 1) DELETE FROM products")


def test_runaway_query_is_stopped():
    box = SqlSandbox({}, time_limit_s=0.2)
    sql = (
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) "
        "SELECT count(*) FROM n"
    )
    with pytest.raises(SqlError, match="stopped after"):
        box.run(sql)


def test_large_results_are_capped(sandbox):
    out = sandbox.run("SELECT * FROM daily_metrics")
    assert out["row_count"] == 200
    assert out["truncated"] is True
