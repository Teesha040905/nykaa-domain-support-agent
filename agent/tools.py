"""
Order-status tool: check_order_status(record_id) -> dict.

Escalation score formula
-------------------------
    escalation_score = DELAY_WEIGHT * delayed_component + RECENCY_WEIGHT * normalized_recency

    delayed_component  = 1.0 if order["delayed_shipment"] else 0.0
    normalized_recency = order["days_since_created"] / 30   (clamped to [0, 1])

Weights: DELAY_WEIGHT = 0.6, RECENCY_WEIGHT = 0.4.

Rationale: a delayed shipment is a direct, confirmed service failure, so it
is weighted more heavily (0.6) than recency. Recency (0.4) still matters
because an order that has been open for a long time without resolving is
more likely to need proactive attention even if it was never formally
flagged as delayed. Both weights sum to 1.0 so the score stays in [0, 1].

Escalation threshold
---------------------
The threshold is NOT a hardcoded number. It is computed as the 80th
percentile of escalation_score across the full ORDERS dataset (see
`compute_escalation_threshold`), i.e. only the top ~20% highest-risk orders
are flagged `escalation_required`. The actual computed value is printed by
`python -m agent.tools` and used at runtime by `check_order_status`.
"""

import statistics

from dataset import ORDERS, OrderRecord, get_order

DELAY_WEIGHT = 0.6
RECENCY_WEIGHT = 0.4
RECENCY_NORMALIZATION_DAYS = 30
ESCALATION_PERCENTILE = 80


def compute_escalation_score(order: OrderRecord) -> float:
    delayed_component = 1.0 if order["delayed_shipment"] else 0.0
    normalized_recency = min(order["days_since_created"] / RECENCY_NORMALIZATION_DAYS, 1.0)
    score = DELAY_WEIGHT * delayed_component + RECENCY_WEIGHT * normalized_recency
    return round(score, 4)


def compute_escalation_threshold(orders: list[OrderRecord] = ORDERS, percentile: int = ESCALATION_PERCENTILE) -> float:
    scores = sorted(compute_escalation_score(o) for o in orders)
    # statistics.quantiles with n=100 gives the 1st..99th percentile cut points.
    cut_points = statistics.quantiles(scores, n=100, method="inclusive")
    return round(cut_points[percentile - 1], 4)


# Computed once at import time from the actual dataset distribution.
ESCALATION_THRESHOLD = compute_escalation_threshold()


def check_order_status(record_id: str) -> dict:
    """
    Look up an order by record_id and return its status, value, and escalation
    signal. Raises KeyError if the record_id is not found in the dataset.
    """
    order = get_order(record_id)
    if order is None:
        raise KeyError(f"Unknown record_id: {record_id}")

    score = compute_escalation_score(order)
    return {
        "record_id": order["record_id"],
        "status": order["status"],
        "order_value_inr": order["order_value_inr"],
        "escalation_score": score,
        "escalation_required": score >= ESCALATION_THRESHOLD,
        "escalation_threshold": ESCALATION_THRESHOLD,
    }


if __name__ == "__main__":
    print(f"Escalation threshold (P{ESCALATION_PERCENTILE}): {ESCALATION_THRESHOLD}")
    sample_ids = [o["record_id"] for o in ORDERS[:5]]
    for rid in sample_ids:
        print(check_order_status(rid))
