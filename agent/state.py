"""LangGraph agent state definition."""

from typing import Optional, TypedDict


class AgentState(TypedDict, total=False):
    thread_id: str
    trace_id: str
    started_at: float  # time.monotonic() at graph start; drives the global timeout check
    raw_query: str
    masked_query: str
    injection_detected: bool
    blocked: bool
    intent: str  # "policy" | "order_status" | "fallback"
    record_id: Optional[str]
    retrieved_docs: list[dict]
    top_similarity: float
    grounded: bool
    order_info: Optional[dict]
    answer: str
    structured_response: dict
    node_log: list[str]  # observability: order of node execution
    node_log_note: str  # set when a node hit a timeout/retry-exhaustion fallback
