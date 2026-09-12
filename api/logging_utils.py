"""
Structured JSON Lines request logging.

Each log line is one JSON object with: timestamp, trace_id, request_type,
latency_ms, status, and metadata. Raw PII must never be written here --
callers are required to pass the masked request text, never the raw text.
"""

import json
import os
import threading
import uuid
from datetime import datetime, timezone

LOG_FILE_PATH = os.environ.get(
    "LOG_FILE_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "requests.jsonl"),
)

_lock = threading.Lock()


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]


def log_request(
    trace_id: str,
    request_type: str,
    latency_ms: float,
    status: str,
    masked_query: str,
    metadata: dict | None = None,
    log_path: str = LOG_FILE_PATH,
) -> dict:
    """Append one structured JSONL record. `masked_query` MUST already be PII-masked."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "trace_id": trace_id,
        "request_type": request_type,
        "latency_ms": round(latency_ms, 2),
        "status": status,
        "masked_query": masked_query,
        "metadata": metadata or {},
    }

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with _lock:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    return record
