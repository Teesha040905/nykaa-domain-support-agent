"""
Exponential backoff retry decorator.

Configuration:
    max_attempts:     total attempts including the first (default 3)
    initial_interval:  base sleep before the first retry, in seconds
    max_interval:      sleep is capped at this value
    jitter:            random +/- fraction of the computed interval, to
                        avoid thundering-herd retries in a real system
    retry_on:          tuple of exception types considered transient and
                        worth retrying (default: (Exception,), i.e. retry
                        on anything). Callers with a known deterministic
                        failure mode -- e.g. check_order_status raising
                        KeyError for an order ID that will NEVER exist no
                        matter how many times you look it up -- should
                        narrow this to the actually-transient exception
                        types, so a permanent failure fails fast instead
                        of wasting max_attempts-1 backoff sleeps on a
                        retry that cannot possibly succeed.

Backoff formula: interval = min(initial_interval * 2**(attempt-1), max_interval)
                 interval *= (1 + uniform(-jitter, +jitter))
"""

import random
import time
from functools import wraps


class RetryConfig:
    def __init__(self, max_attempts=3, initial_interval=0.05, max_interval=1.0, jitter=0.1, retry_on=(Exception,)):
        self.max_attempts = max_attempts
        self.initial_interval = initial_interval
        self.max_interval = max_interval
        self.jitter = jitter
        self.retry_on = retry_on


def compute_backoff(attempt: int, config: RetryConfig, rng: random.Random | None = None) -> float:
    rng = rng or random
    base = min(config.initial_interval * (2 ** (attempt - 1)), config.max_interval)
    jitter_factor = 1 + rng.uniform(-config.jitter, config.jitter)
    return max(base * jitter_factor, 0.0)


def retry_with_backoff(config: RetryConfig | None = None, sleep_fn=time.sleep):
    """
    Decorator: retries the wrapped function up to config.max_attempts times
    on any exception matching config.retry_on, sleeping with exponential
    backoff + jitter between attempts. Re-raises the last exception if all
    attempts fail. An exception NOT in config.retry_on propagates
    immediately on the first attempt, without consuming any retries.
    """
    config = config or RetryConfig()

    def decorator(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            last_exc = None
            for attempt in range(1, config.max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except config.retry_on as exc:
                    last_exc = exc
                    if attempt < config.max_attempts:
                        sleep_fn(compute_backoff(attempt, config))
            raise last_exc
        return wrapped
    return decorator
