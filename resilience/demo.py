"""
Deterministic resilience demonstrations (Task 16):
  1. Retry recovery: call 1 fails, call 2 fails, call 3 succeeds.
  2. Node timeout: a slow node exceeds its per-node timeout budget.
  3. Global graph timeout: cumulative node time exceeds the graph deadline.

Uses small delays (tens of milliseconds) so the demo runs quickly.

Run: python -m resilience.demo
"""

import json
import os

from resilience.retry import RetryConfig, retry_with_backoff
from resilience.timeout import GraphTimeoutError, GraphTimeoutGuard, NodeTimeoutError, run_with_timeout

EVIDENCE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evaluation", "transcripts", "resilience_demo.json"
)


def demo_retry_recovery() -> dict:
    call_log = []
    call_count = {"n": 0}

    config = RetryConfig(max_attempts=3, initial_interval=0.01, max_interval=0.05, jitter=0.1)

    @retry_with_backoff(config, sleep_fn=lambda s: call_log.append(f"sleep_{round(s, 4)}s"))
    def flaky_call():
        call_count["n"] += 1
        call_log.append(f"attempt_{call_count['n']}")
        if call_count["n"] < 3:
            raise ConnectionError(f"transient failure on attempt {call_count['n']}")
        return "success"

    result = flaky_call()
    return {
        "result": result,
        "total_attempts": call_count["n"],
        "call_log": call_log,
        "config": {
            "max_attempts": config.max_attempts,
            "initial_interval": config.initial_interval,
            "max_interval": config.max_interval,
            "jitter": config.jitter,
            "retry_on": [exc.__name__ for exc in config.retry_on],
        },
    }


def demo_node_timeout() -> dict:
    import time

    def slow_node(state):
        time.sleep(0.3)
        return {"done": True}

    try:
        run_with_timeout(slow_node, timeout_seconds=0.05, state={})
        return {"timed_out": False}
    except NodeTimeoutError as exc:
        return {"timed_out": True, "error": str(exc)}


def demo_global_timeout() -> dict:
    import time

    guard = GraphTimeoutGuard(timeout_seconds=0.1)
    steps = []
    try:
        for i in range(5):
            time.sleep(0.05)
            elapsed = guard.check()
            steps.append({"step": i, "elapsed_seconds": round(elapsed, 4), "ok": True})
        return {"timed_out": False, "steps": steps}
    except GraphTimeoutError as exc:
        steps.append({"error": str(exc)})
        return {"timed_out": True, "steps": steps}


def run_all_demos() -> dict:
    evidence = {
        "retry_recovery": demo_retry_recovery(),
        "node_timeout": demo_node_timeout(),
        "global_timeout": demo_global_timeout(),
    }
    os.makedirs(os.path.dirname(EVIDENCE_PATH), exist_ok=True)
    with open(EVIDENCE_PATH, "w", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)
    return evidence


if __name__ == "__main__":
    evidence = run_all_demos()
    print(json.dumps(evidence, indent=2))
