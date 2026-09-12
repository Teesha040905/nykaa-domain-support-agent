import pytest

from dataset import ORDERS
from agent.tools import (
    check_order_status,
    compute_escalation_score,
    compute_escalation_threshold,
    ESCALATION_THRESHOLD,
    DELAY_WEIGHT,
    RECENCY_WEIGHT,
)


def test_check_order_status_known_record():
    record_id = ORDERS[0]["record_id"]
    result = check_order_status(record_id)
    assert result["record_id"] == record_id
    assert result["status"] == ORDERS[0]["status"]
    assert result["order_value_inr"] == ORDERS[0]["order_value_inr"]
    assert 0.0 <= result["escalation_score"] <= 1.0


def test_check_order_status_unknown_record_raises():
    with pytest.raises(KeyError):
        check_order_status("ORD9999")


def test_weights_sum_to_one():
    assert DELAY_WEIGHT + RECENCY_WEIGHT == pytest.approx(1.0)


def test_delayed_order_scores_higher_than_identical_non_delayed():
    base = {"record_id": "X", "category": "Beauty", "status": "Shipped",
            "order_value_inr": 1000, "days_since_created": 10, "delayed_shipment": False}
    delayed = dict(base, delayed_shipment=True)
    assert compute_escalation_score(delayed) > compute_escalation_score(base)


def test_more_recent_days_scores_higher():
    base = {"record_id": "X", "category": "Beauty", "status": "Shipped",
            "order_value_inr": 1000, "days_since_created": 5, "delayed_shipment": False}
    older = dict(base, days_since_created=25)
    assert compute_escalation_score(older) > compute_escalation_score(base)


def test_threshold_is_dataset_derived_80th_percentile():
    threshold = compute_escalation_threshold(ORDERS, percentile=80)
    assert threshold == ESCALATION_THRESHOLD
    scores = sorted(compute_escalation_score(o) for o in ORDERS)
    # roughly 20% of orders should sit at/above the threshold
    above = [s for s in scores if s >= threshold]
    ratio = len(above) / len(scores)
    assert 0.05 <= ratio <= 0.35
