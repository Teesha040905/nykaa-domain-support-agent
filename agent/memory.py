"""
Persisted conversation memory backed by a single JSON file, keyed by
thread_id. Each thread stores an ordered list of {role, content} turns.

This is intentionally a plain JSON file (not the LangGraph checkpointer,
which handles graph execution state separately in resilience/checkpoint.py)
so conversation history can be inspected/demoed independently of graph
internals.
"""

import json
import os
import threading
from datetime import datetime, timezone

DEFAULT_MEMORY_PATH = os.environ.get(
    "MEMORY_STORE_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evaluation", "transcripts", "memory_store.json"),
)

_lock = threading.Lock()


class ConversationMemory:
    def __init__(self, path: str = DEFAULT_MEMORY_PATH):
        self.path = path
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if not os.path.exists(self.path):
            self._write({})

    def _read(self) -> dict:
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def _write(self, data: dict) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def get_history(self, thread_id: str) -> list[dict]:
        with _lock:
            data = self._read()
            return data.get(thread_id, [])

    def append_turn(self, thread_id: str, role: str, content: str) -> None:
        with _lock:
            data = self._read()
            thread = data.setdefault(thread_id, [])
            thread.append({
                "role": role,
                "content": content,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            self._write(data)

    def reset_thread(self, thread_id: str) -> None:
        """Explicitly clear a thread's history -- used to start a fresh conversation."""
        with _lock:
            data = self._read()
            data[thread_id] = []
            self._write(data)

    def thread_exists(self, thread_id: str) -> bool:
        with _lock:
            data = self._read()
            return thread_id in data and len(data[thread_id]) > 0
