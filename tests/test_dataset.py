from dataset import (
    CATEGORIES,
    STATUSES,
    ORDERS,
    generate_orders,
    report,
    SEED,
    NUM_ORDERS,
)


def test_at_least_40_orders():
    assert len(ORDERS) >= 40


def test_all_categories_present():
    seen = {o["category"] for o in ORDERS}
    assert seen == set(CATEGORIES)


def test_each_category_at_least_3():
    r = report(ORDERS)
    for cat in CATEGORIES:
        assert r["by_category"].get(cat, 0) >= 3


def test_all_statuses_present():
    seen = {o["status"] for o in ORDERS}
    assert seen == set(STATUSES)


def test_delayed_shipment_within_bounds():
    r = report(ORDERS)
    pct = r["delayed_shipment_percentage"]
    assert 10.0 <= pct <= 30.0


def test_days_since_created_bounds():
    for o in ORDERS:
        assert 0 <= o["days_since_created"] <= 30


def test_order_value_positive():
    for o in ORDERS:
        assert o["order_value_inr"] > 0


def test_record_ids_unique():
    ids = [o["record_id"] for o in ORDERS]
    assert len(ids) == len(set(ids))


def test_reproducibility_same_seed():
    a = generate_orders(NUM_ORDERS, SEED)
    b = generate_orders(NUM_ORDERS, SEED)
    assert a == b


def test_different_seed_changes_data():
    a = generate_orders(NUM_ORDERS, SEED)
    b = generate_orders(NUM_ORDERS, SEED + 1)
    assert a != b
