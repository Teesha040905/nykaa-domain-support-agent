import json
import time

import pytest

from resilience.retry import RetryConfig, retry_with_backoff, compute_backoff
from resilience.timeout import GraphTimeoutError, GraphTimeoutGuard, NodeTimeoutError, run_with_timeout
from resilience.demo import demo_retry_recovery, demo_node_timeout, demo_global_timeout, run_all_demos


def test_retry_recovers_after_two_failures():
    evidence = demo_retry_recovery()
    assert evidence["result"] == "success"
    assert evidence["total_attempts"] == 3
    assert evidence["call_log"][0] == "attempt_1"
    assert evidence["call_log"][2] == "attempt_2"
    assert evidence["call_log"][4] == "attempt_3"


def test_retry_exhausts_and_raises_when_always_failing():
    config = RetryConfig(max_attempts=2, initial_interval=0.001, max_interval=0.01, jitter=0.0)

    @retry_with_backoff(config, sleep_fn=lambda s: None)
    def always_fails():
        raise ValueError("permanent failure")

    with pytest.raises(ValueError):
        always_fails()


def test_backoff_grows_exponentially_and_respects_cap():
    config = RetryConfig(max_attempts=5, initial_interval=0.1, max_interval=0.3, jitter=0.0)
    intervals = [compute_backoff(attempt, config) for attempt in range(1, 5)]
    assert intervals[0] == pytest.approx(0.1)
    assert intervals[1] == pytest.approx(0.2)
    assert intervals[2] == pytest.approx(0.3)  # capped
    assert intervals[3] == pytest.approx(0.3)  # capped


def test_node_timeout_returns_promptly_even_if_underlying_call_never_returns():
    # Regression test: run_with_timeout previously used ThreadPoolExecutor,
    # whose context-manager __exit__ calls shutdown(wait=True) and BLOCKS
    # until the worker thread finishes -- even after the timeout already
    # fired internally. That made the "timeout" only raise once the stuck
    # call itself finished, not at the configured timeout boundary.
    def much_slower_than_timeout(state):
        time.sleep(2.0)
        return state

    start = time.monotonic()
    with pytest.raises(NodeTimeoutError):
        run_with_timeout(much_slower_than_timeout, timeout_seconds=0.1, state={})
    elapsed = time.monotonic() - start

    # Must return close to the timeout boundary (0.1s), not wait for the
    # full 2.0s the stuck call actually takes.
    assert elapsed < 1.0


def test_node_timeout_fires_for_slow_function():
    def slow(state):
        time.sleep(0.2)
        return state

    with pytest.raises(NodeTimeoutError):
        run_with_timeout(slow, timeout_seconds=0.02, state={})


def test_node_timeout_does_not_fire_for_fast_function():
    def fast(state):
        return {"ok": True}

    result = run_with_timeout(fast, timeout_seconds=1.0, state={})
    assert result == {"ok": True}


def test_global_timeout_guard_fires_after_deadline():
    guard = GraphTimeoutGuard(timeout_seconds=0.02)
    time.sleep(0.05)
    with pytest.raises(GraphTimeoutError):
        guard.check()


def test_global_timeout_guard_passes_before_deadline():
    guard = GraphTimeoutGuard(timeout_seconds=1.0)
    elapsed = guard.check()
    assert elapsed < 1.0


def test_demo_node_timeout_reports_timeout():
    result = demo_node_timeout()
    assert result["timed_out"] is True


def test_demo_global_timeout_reports_timeout():
    result = demo_global_timeout()
    assert result["timed_out"] is True


def test_run_all_demos_output_is_json_serializable(tmp_path, monkeypatch):
    # Regression test: run_all_demos() previously crashed with
    # "TypeError: Object of type type is not JSON serializable" because it
    # dumped vars(RetryConfig) directly, and RetryConfig.retry_on holds
    # exception CLASSES (not JSON-safe) once retry_on became configurable.
    import resilience.demo as demo_module

    fake_path = tmp_path / "resilience_demo.json"
    monkeypatch.setattr(demo_module, "EVIDENCE_PATH", str(fake_path))

    evidence = run_all_demos()

    assert fake_path.exists()
    reloaded = json.loads(fake_path.read_text(encoding="utf-8"))
    assert reloaded["retry_recovery"]["result"] == "success"
    assert evidence["retry_recovery"]["config"]["retry_on"] == ["Exception"]
