import pytest

from agent.policy import PolicyLimits, ProductFacts, decide


def product(**over) -> ProductFacts:
    base = {
        "id": "SKU-001",
        "price": 139.0,
        "unit_cost": 42.0,
        "stock": 310,
        "status": "active",
        "supplier_max_restock": 500,
    }
    return ProductFacts(**(base | over))


def test_reads_and_analysis_are_allowed():
    assert decide("list_products", "read", {}, None).verdict == "allow"
    assert decide("run_sql", "analysis", {"sql": "select 1"}, None).verdict == "allow"


def test_valid_writes_need_a_human():
    assert decide("update_price", "write", {"price": 99.0}, product()).verdict == "ask"
    hidden = product(id="SKU-014", status="hidden")
    assert decide("update_status", "write", {"status": "active"}, hidden).verdict == "ask"
    lamp = product(id="SKU-008", unit_cost=28.0, stock=105, supplier_max_restock=400)
    assert decide("create_restock_order", "write", {"quantity": 178}, lamp).verdict == "ask"


def test_price_below_unit_cost_is_blocked():
    d = decide("update_price", "write", {"price": 40.0}, product(price=50.0))
    assert d.verdict == "block"
    assert any("below unit cost" in r for r in d.reasons)


def test_price_equal_to_unit_cost_is_allowed_to_ask():
    assert decide("update_price", "write", {"price": 42.0}, product(price=50.0)).verdict == "ask"


@pytest.mark.parametrize(
    ("new_price", "verdict"),
    [(99.0, "ask"), (97.3, "ask"), (97.29, "block"), (180.7, "ask"), (180.71, "block")],
)
def test_thirty_percent_single_step_limit(new_price, verdict):
    # 139 -> 97.30 is exactly -30%; 139 -> 180.70 is exactly +30%.
    assert decide("update_price", "write", {"price": new_price}, product()).verdict == verdict


def test_discounting_out_of_stock_product_is_blocked():
    cable = product(id="SKU-019", price=18.0, unit_cost=6.0, stock=0)
    d = decide("update_price", "write", {"price": 14.0}, cable)
    assert d.verdict == "block"
    assert any("out of stock" in r for r in d.reasons)
    # Raising the price of an out-of-stock item is not a discount: a human decides.
    assert decide("update_price", "write", {"price": 19.0}, cable).verdict == "ask"


def test_restock_over_5000_is_blocked():
    lamp = product(id="SKU-008", unit_cost=28.0, supplier_max_restock=400)
    d = decide("create_restock_order", "write", {"quantity": 300}, lamp)  # $8,400
    assert d.verdict == "block"
    assert any("$8,400.00" in r for r in d.reasons)
    assert decide("create_restock_order", "write", {"quantity": 179}, lamp).verdict == "block"


def test_restock_above_supplier_max_and_non_positive_are_blocked():
    cable = product(id="SKU-007", unit_cost=4.5, supplier_max_restock=800)
    assert decide("create_restock_order", "write", {"quantity": 900}, cable).verdict == "block"
    assert decide("create_restock_order", "write", {"quantity": 0}, cable).verdict == "block"


def test_open_restock_order_is_a_warning_not_a_block():
    cable = product(id="SKU-019", unit_cost=6.0, stock=0, supplier_max_restock=600)
    d = decide("create_restock_order", "write", {"quantity": 100}, cable, open_restock_qty=300)
    assert d.verdict == "ask"
    assert "300 units on open restock orders" in d.warnings[0]


def test_unknown_product_and_unknown_write_tool_are_blocked():
    assert decide("update_price", "write", {"product_id": "SKU-999", "price": 5}, None).verdict == (
        "block"
    )
    assert decide("delete_product", "write", {}, product()).verdict == "block"


def test_no_op_writes_are_blocked():
    assert decide("update_price", "write", {"price": 139.0}, product()).verdict == "block"
    assert decide("update_status", "write", {"status": "active"}, product()).verdict == "block"


def test_limits_are_configurable():
    strict = PolicyLimits(max_price_change_pct=10.0, max_restock_total=1000.0)
    assert decide("update_price", "write", {"price": 120.0}, product(), limits=strict).verdict == (
        "block"
    )
