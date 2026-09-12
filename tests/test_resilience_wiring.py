"""
Proves resilience mechanisms are wired into the LIVE graph nodes
(agent/nodes.py), not just demonstrated in isolation (resilience/demo.py).
"""

import time

import pytest

import agent.nodes as nodes
from rag.vectorstore import build_both_collections
from agent.graph import run_query


@pytest.fixture(scope="module", autouse=True)
def ensure_collections_built():
    build_both_collections()


def test_rag_node_falls_back_cleanly_when_retrieval_hangs(monkeypatch):
    def hang(*args, **kwargs):
        time.sleep(10)

    monkeypatch.setattr(nodes, "_retrieve_with_retry", hang)

    start = time.monotonic()
    state = run_query("What is the return policy?", thread_id="wiring-test-rag-timeout")
    elapsed = time.monotonic() - start

    # Must return close to NODE_TIMEOUT_SECONDS (5s), not wait for the
    # 10s hang to actually finish.
    assert elapsed < nodes.NODE_TIMEOUT_SECONDS + 2.0
    assert state["structured_response"]["answer"] == nodes.TIMEOUT_FALLBACK_ANSWER
    assert state["structured_response"]["grounded"] is False


def test_order_tool_node_retries_transient_error_then_succeeds(monkeypatch):
    call_count = {"n": 0}
    real_check_order_status = nodes.check_order_status

    def flaky(record_id):
        call_count["n"] += 1
        if call_count["n"] < 2:
            raise ConnectionError("simulated transient lookup failure")
        return real_check_order_status(record_id)

    monkeypatch.setattr(nodes, "check_order_status", flaky)
    # sleep_fn patched onto the already-decorated function's retry loop via
    # a fast RetryConfig would require rebuilding the decorator; instead we
    # rely on the real (small) backoff intervals configured for order
    # lookups (initial_interval=0.2s), which keeps this test's total retry
    # wait under half a second.

    state = run_query("What is the status of order ORD0001?", thread_id="wiring-test-order-retry")

    assert call_count["n"] == 2  # first call failed, second succeeded
    assert state["structured_response"]["intent"] == "order_status"
    assert state["structured_response"]["order"]["record_id"] == "ORD0001"


def test_order_tool_node_does_not_retry_permanent_not_found(monkeypatch):
    call_count = {"n": 0}

    def always_not_found(record_id):
        call_count["n"] += 1
        raise KeyError(f"Unknown record_id: {record_id}")

    monkeypatch.setattr(nodes, "check_order_status", always_not_found)

    start = time.monotonic()
    state = run_query("What is the status of order ORD9999?", thread_id="wiring-test-order-notfound")
    elapsed = time.monotonic() - start

    # KeyError must NOT be retried -- exactly one call, and no backoff
    # sleeps consumed (would otherwise add ~0.2s+0.4s of pointless delay).
    assert call_count["n"] == 1
    assert elapsed < 0.5
    assert "could not find" in state["structured_response"]["answer"].lower()
