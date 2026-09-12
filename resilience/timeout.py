"""
Per-node timeout and global graph timeout.

Implementation note (a real bug this module previously had, now fixed):
`concurrent.futures.ThreadPoolExecutor` is the "obvious" way to bound a
call's execution time, but its context-manager `__exit__` calls
`shutdown(wait=True)`, which BLOCKS until the worker thread actually
finishes -- even after `future.result(timeout=...)` has already raised
`TimeoutError`. That means a truly stuck call (e.g. one that never
returns) would make `run_with_timeout` hang for as long as the stuck call
runs, not for `timeout_seconds`, defeating the point of a timeout. This
was verified directly: wrapping a 5-second sleep with a 0.1s timeout
raised only after the full 5 seconds, not after 0.1s.

The fix: spawn a plain `threading.Thread(daemon=True)` and hand results
back through a `queue.Queue`, then `thread.join(timeout_seconds)`. If the
thread is still alive after the join, we raise immediately and abandon
it. Python cannot forcibly kill a running thread -- that abandoned thread
keeps running in the background until it finishes on its own -- but
because it is a daemon thread (unlike a ThreadPoolExecutor worker), it
does NOT block the caller from returning promptly, and it does NOT block
interpreter shutdown either. This is the standard accepted trade-off for
cooperative timeouts in pure Python without subprocess-level isolation
(which would require picklable args/results and re-initializing any
in-process state such as the embedding model in a fresh process --
overkill for this project's scope).
"""

import queue
import threading
import time


class NodeTimeoutError(Exception):
    pass


class GraphTimeoutError(Exception):
    pass


def run_with_timeout(fn, timeout_seconds: float, *args, error_cls=NodeTimeoutError, **kwargs):
    """
    Run fn(*args, **kwargs) on a daemon thread, raising error_cls if it has
    not produced a result within timeout_seconds. Returns promptly at the
    timeout boundary regardless of whether the underlying call ever
    finishes (see module docstring for why this matters).
    """
    result_queue: "queue.Queue[tuple[str, object]]" = queue.Queue(maxsize=1)

    def target():
        try:
            result_queue.put(("ok", fn(*args, **kwargs)))
        except Exception as exc:  # noqa: BLE001 -- deliberately re-raised in the caller's thread
            result_queue.put(("error", exc))

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout_seconds)

    if thread.is_alive():
        raise error_cls(f"Execution exceeded {timeout_seconds}s timeout")

    status, value = result_queue.get_nowait()
    if status == "error":
        raise value
    return value


def with_node_timeout(timeout_seconds: float):
    """Decorator applying a per-node timeout to a LangGraph node function."""
    def decorator(fn):
        def wrapped(state):
            return run_with_timeout(fn, timeout_seconds, state, error_cls=NodeTimeoutError)
        wrapped.__name__ = fn.__name__
        return wrapped
    return decorator


class GraphTimeoutGuard:
    """
    Tracks elapsed wall-clock time across an entire graph run and raises
    GraphTimeoutError if the deadline is exceeded when checked.
    """

    def __init__(self, timeout_seconds: float):
        self.timeout_seconds = timeout_seconds
        self.start_time = time.monotonic()

    def check(self):
        elapsed = time.monotonic() - self.start_time
        if elapsed > self.timeout_seconds:
            raise GraphTimeoutError(f"Graph execution exceeded global timeout of {self.timeout_seconds}s (elapsed {elapsed:.3f}s)")
        return elapsed
