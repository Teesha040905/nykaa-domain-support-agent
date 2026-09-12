"""
Deterministic synthetic order dataset for the Nykaa Domain Support Agent.

Design rationale (see README.md "Dataset design" section for the full writeup):

- SEED = 42, a fixed, documented seed passed to `random.Random(SEED)`. Using a
  dedicated Random instance (rather than seeding the global `random` module)
  keeps generation isolated and reproducible even if other code in the
  process also uses randomness.

- Category generation: categories are assigned round-robin-with-shuffle. We
  first place 3 guaranteed records per category (5 categories * 3 = 15
  records), then fill the remaining records by sampling categories uniformly
  at random. This guarantees the ">=3 per category" constraint structurally
  instead of hoping random sampling satisfies it.

- Status generation: similarly, each of the 5 statuses is guaranteed to
  appear at least once via a first pass, then the remaining records draw a
  status from a weighted distribution (Delivered/Shipped are most common in
  a real storefront funnel; Returned/Refunded/Placed are rarer) using
  `random.choices`.

- Order value: drawn uniformly from INR 199 to INR 4999, a realistic range
  for a beauty/fashion/electronics/home/footwear marketplace basket (from a
  single lipstick to a mid-range electronics accessory).

- days_since_created: integer uniform in [0, 30], representing a rolling
  30-day support window.

- delayed_shipment: generated so the *overall* delay rate lands strictly
  between 10% and 30%. We compute a target count from a delay rate sampled
  uniformly in [0.15, 0.25] (the middle of the allowed band, to stay safely
  inside 10-30% regardless of rounding), then mark that many randomly chosen
  records as delayed. This is deterministic (driven by the same seeded
  Random) and avoids editing individual records by hand.
"""

import random
from typing import TypedDict

SEED = 42
NUM_ORDERS = 60  # >= 40 required

CATEGORIES = ["Apparel", "Electronics", "Home", "Footwear", "Beauty"]
STATUSES = ["Placed", "Shipped", "Delivered", "Returned", "Refunded"]

# Weighted so Delivered/Shipped dominate like a real order funnel.
STATUS_WEIGHTS = {
    "Placed": 0.15,
    "Shipped": 0.20,
    "Delivered": 0.40,
    "Returned": 0.15,
    "Refunded": 0.10,
}

MIN_ORDER_VALUE_INR = 199
MAX_ORDER_VALUE_INR = 4999

MIN_DELAY_RATE = 0.15
MAX_DELAY_RATE = 0.25


class OrderRecord(TypedDict):
    record_id: str
    category: str
    status: str
    order_value_inr: int
    days_since_created: int
    delayed_shipment: bool


def _build_category_sequence(rng: random.Random, n: int) -> list[str]:
    """Guarantee >=3 per category, then fill the rest uniformly at random."""
    guaranteed = CATEGORIES * 3  # 15 records, exactly 3 per category
    remaining = n - len(guaranteed)
    filler = [rng.choice(CATEGORIES) for _ in range(remaining)]
    sequence = guaranteed + filler
    rng.shuffle(sequence)
    return sequence


def _build_status_sequence(rng: random.Random, n: int) -> list[str]:
    """Guarantee every status appears >=1, then fill via weighted sampling."""
    guaranteed = list(STATUSES)  # one of each, 5 records
    remaining = n - len(guaranteed)
    weights = [STATUS_WEIGHTS[s] for s in STATUSES]
    filler = rng.choices(STATUSES, weights=weights, k=remaining)
    sequence = guaranteed + filler
    rng.shuffle(sequence)
    return sequence


def _build_delay_flags(rng: random.Random, n: int) -> list[bool]:
    """Pick a target delay rate in [0.15, 0.25] and mark that many orders delayed."""
    target_rate = rng.uniform(MIN_DELAY_RATE, MAX_DELAY_RATE)
    target_count = round(n * target_rate)
    flags = [False] * n
    delayed_indices = rng.sample(range(n), target_count)
    for idx in delayed_indices:
        flags[idx] = True
    return flags


def generate_orders(n: int = NUM_ORDERS, seed: int = SEED) -> list[OrderRecord]:
    rng = random.Random(seed)

    categories = _build_category_sequence(rng, n)
    statuses = _build_status_sequence(rng, n)
    delay_flags = _build_delay_flags(rng, n)

    orders: list[OrderRecord] = []
    for i in range(n):
        record: OrderRecord = {
            "record_id": f"ORD{i + 1:04d}",
            "category": categories[i],
            "status": statuses[i],
            "order_value_inr": rng.randint(MIN_ORDER_VALUE_INR, MAX_ORDER_VALUE_INR),
            "days_since_created": rng.randint(0, 30),
            "delayed_shipment": delay_flags[i],
        }
        orders.append(record)
    return orders


ORDERS: list[OrderRecord] = generate_orders()


def get_order(record_id: str) -> OrderRecord | None:
    for order in ORDERS:
        if order["record_id"] == record_id:
            return order
    return None


def report(orders: list[OrderRecord] | None = None) -> dict:
    orders = orders if orders is not None else ORDERS
    total = len(orders)
    by_category: dict[str, int] = {}
    by_status: dict[str, int] = {}
    delayed_count = 0

    for o in orders:
        by_category[o["category"]] = by_category.get(o["category"], 0) + 1
        by_status[o["status"]] = by_status.get(o["status"], 0) + 1
        if o["delayed_shipment"]:
            delayed_count += 1

    delayed_pct = 100.0 * delayed_count / total if total else 0.0

    return {
        "total_orders": total,
        "by_category": by_category,
        "by_status": by_status,
        "delayed_shipment_count": delayed_count,
        "delayed_shipment_percentage": round(delayed_pct, 2),
    }


def print_report() -> None:
    r = report()
    print(f"Total orders: {r['total_orders']}")
    print("Counts by category:")
    for cat, count in sorted(r["by_category"].items()):
        print(f"  {cat}: {count}")
    print("Counts by status:")
    for status, count in sorted(r["by_status"].items()):
        print(f"  {status}: {count}")
    print(f"Delayed shipment count: {r['delayed_shipment_count']}")
    print(f"Delayed shipment percentage: {r['delayed_shipment_percentage']}%")


if __name__ == "__main__":
    print_report()
