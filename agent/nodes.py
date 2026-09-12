"""
LangGraph node implementations.

Nodes:
    input_guard_node      -- PII masking + prompt-injection detection
    intent_router_node    -- classifies intent: policy / order_status / fallback
    rag_node               -- policy route: retrieve + grounded generation
    order_tool_node        -- order route: check_order_status tool call
    output_guard_node      -- groundedness re-check on the final answer
    structured_response_node -- builds + validates the StructuredResponse

Resilience wiring: rag_node and order_tool_node are the two nodes that do
real work (vector retrieval / dataset lookup), so they are the ones
wrapped with a per-node timeout (resilience.timeout.run_with_timeout) and
exponential-backoff retry (resilience.retry.retry_with_backoff) around
their I/O call. A GraphTimeoutError is also raised if the whole run has
exceeded GLOBAL_TIMEOUT_SECONDS since state["started_at"], checked at the
top of each of those two nodes. Both failure modes are caught and turned
into a safe fallback response rather than propagating an unhandled
exception out of graph.invoke().
"""

import re
import time

from agent.guardrails import mask_pii, detect_prompt_injection, check_output_groundedness
from agent.schemas import StructuredResponse, safe_validate_response
from agent.tools import check_order_status
from rag.grounded_generation import SIMILARITY_THRESHOLD, MockLLM, FALLBACK_ANSWER
from rag.retrieval import retrieve_dedup_by_document
from resilience.retry import RetryConfig, retry_with_backoff
from resilience.timeout import GraphTimeoutError, NodeTimeoutError, run_with_timeout

RECORD_ID_REGEX = re.compile(r"\bORD\d{4}\b", re.IGNORECASE)
ORDER_INTENT_KEYWORDS = ("order", "status", "shipment", "track", "delivery of my", "where is my")

NODE_TIMEOUT_SECONDS = 5.0
GLOBAL_TIMEOUT_SECONDS = 15.0

# Retrieval failures (Chroma/embedding call trouble) are treated as
# transient -- retry on anything.
RETRIEVAL_RETRY_CONFIG = RetryConfig(max_attempts=3, initial_interval=0.2, max_interval=2.0, jitter=0.2)

# Order lookup failures are retried ONLY for plausible transient causes.
# KeyError ("no such order") is deterministic -- retrying it 3 times with
# backoff sleeps would just waste ~0.6s guaranteeing the same failure.
ORDER_LOOKUP_RETRY_CONFIG = RetryConfig(
    max_attempts=3, initial_interval=0.2, max_interval=2.0, jitter=0.2,
    retry_on=(ConnectionError, TimeoutError, OSError),
)

TIMEOUT_FALLBACK_ANSWER = "This request took too long to process. Please try again."


def _log(state: dict, node_name: str) -> list[str]:
    log = list(state.get("node_log", []))
    log.append(node_name)
    return log


def _check_global_timeout(state: dict) -> None:
    started_at = state.get("started_at")
    if started_at is None:
        return  # no deadline configured for this run (e.g. an older/unrelated caller)
    elapsed = time.monotonic() - started_at
    if elapsed > GLOBAL_TIMEOUT_SECONDS:
        raise GraphTimeoutError(f"Graph execution exceeded global timeout of {GLOBAL_TIMEOUT_SECONDS}s (elapsed {elapsed:.3f}s)")


@retry_with_backoff(RETRIEVAL_RETRY_CONFIG)
def _retrieve_with_retry(query: str, strategy: str, top_k_chunks: int, top_n_docs: int):
    return retrieve_dedup_by_document(query, strategy, top_k_chunks=top_k_chunks, top_n_docs=top_n_docs)


@retry_with_backoff(ORDER_LOOKUP_RETRY_CONFIG)
def _check_order_status_with_retry(record_id: str) -> dict:
    return check_order_status(record_id)


def input_guard_node(state: dict) -> dict:
    raw_query = state["raw_query"]
    mask_result = mask_pii(raw_query)
    injection_result = detect_prompt_injection(raw_query)

    blocked = injection_result["injection_detected"]
    answer = ""
    if blocked:
        answer = "This request could not be processed because it matched a prompt-injection pattern."

    return {
        "masked_query": mask_result["masked_text"],
        "injection_detected": blocked,
        "blocked": blocked,
        "answer": answer if blocked else state.get("answer", ""),
        "node_log": _log(state, "input_guard"),
    }


def intent_router_node(state: dict) -> dict:
    if state.get("blocked"):
        return {"intent": "fallback", "node_log": _log(state, "intent_router")}

    query = state["masked_query"]
    record_match = RECORD_ID_REGEX.search(query)
    lowered = query.lower()

    if record_match:
        intent = "order_status"
        record_id = record_match.group(0).upper()
    elif any(kw in lowered for kw in ORDER_INTENT_KEYWORDS):
        intent = "order_status"
        record_id = None
    else:
        intent = "policy"
        record_id = None

    return {
        "intent": intent,
        "record_id": record_id,
        "node_log": _log(state, "intent_router"),
    }


def route_by_intent(state: dict) -> str:
    """Conditional edge function used after intent_router_node."""
    if state.get("blocked"):
        return "fallback"
    return state["intent"]


def rag_node(state: dict) -> dict:
    query = state["masked_query"]

    try:
        _check_global_timeout(state)
        hits = run_with_timeout(
            _retrieve_with_retry, NODE_TIMEOUT_SECONDS,
            query, "sentence", 10, 3,
            error_cls=NodeTimeoutError,
        )
    except (NodeTimeoutError, GraphTimeoutError) as exc:
        return {
            "answer": TIMEOUT_FALLBACK_ANSWER,
            "grounded": False,
            "structured_response": {"source_documents": []},
            "node_log": _log(state, "rag_node"),
            "node_log_note": str(exc),
        }

    top_similarity = hits[0].similarity if hits else 0.0
    grounded = top_similarity >= SIMILARITY_THRESHOLD

    llm = MockLLM()
    if grounded:
        answer = llm.generate_grounded_answer(query, hits)
        source_docs = [h.parent_doc_id for h in hits]
    else:
        answer = FALLBACK_ANSWER
        source_docs = []

    return {
        "retrieved_docs": [{"parent_doc_id": h.parent_doc_id, "similarity": h.similarity} for h in hits],
        "top_similarity": top_similarity,
        "grounded": grounded,
        "answer": answer,
        "structured_response": {"source_documents": source_docs},
        "node_log": _log(state, "rag_node"),
    }


def order_tool_node(state: dict) -> dict:
    record_id = state.get("record_id")
    if not record_id:
        return {
            "answer": "Please provide a valid order ID (format ORD0001) so I can check its status.",
            "grounded": False,
            "order_info": None,
            "node_log": _log(state, "order_tool_node"),
        }

    try:
        _check_global_timeout(state)
        info = run_with_timeout(
            _check_order_status_with_retry, NODE_TIMEOUT_SECONDS,
            record_id,
            error_cls=NodeTimeoutError,
        )
        answer = (
            f"Order {info['record_id']} is currently '{info['status']}' "
            f"(value INR {info['order_value_inr']}). "
            f"Escalation required: {info['escalation_required']}."
        )
        return {
            "order_info": info,
            "answer": answer,
            "grounded": True,
            "node_log": _log(state, "order_tool_node"),
        }
    except KeyError:
        return {
            "answer": f"I could not find an order with ID {record_id}.",
            "grounded": False,
            "order_info": None,
            "node_log": _log(state, "order_tool_node"),
        }
    except (NodeTimeoutError, GraphTimeoutError) as exc:
        return {
            "answer": TIMEOUT_FALLBACK_ANSWER,
            "grounded": False,
            "order_info": None,
            "node_log": _log(state, "order_tool_node"),
            "node_log_note": str(exc),
        }


def output_guard_node(state: dict) -> dict:
    if state.get("blocked"):
        return {"node_log": _log(state, "output_guard")}

    # A timeout/retry-exhaustion fallback (set by rag_node/order_tool_node,
    # marked via node_log_note) already produced the most specific answer
    # available -- don't let the groundedness re-check below overwrite it
    # with the generic "I don't know" fallback.
    if state.get("node_log_note"):
        return {"node_log": _log(state, "output_guard")}

    if state["intent"] == "policy":
        result = check_output_groundedness(state.get("top_similarity", 0.0), SIMILARITY_THRESHOLD)
        if result["guardrail_fired"]:
            return {"answer": FALLBACK_ANSWER, "grounded": False, "node_log": _log(state, "output_guard")}

    return {"node_log": _log(state, "output_guard")}


def structured_response_node(state: dict) -> dict:
    intent = state.get("intent", "fallback")
    order_info = state.get("order_info")
    payload = {
        "answer": state.get("answer", ""),
        "intent": intent if intent in ("policy", "order_status", "fallback") else "fallback",
        "source_documents": state.get("structured_response", {}).get("source_documents", []),
        "order": order_info,
        "grounded": state.get("grounded", False),
        "escalation_required": bool(order_info and order_info.get("escalation_required")),
        "trace_id": state.get("trace_id"),
    }
    validated: StructuredResponse = safe_validate_response(payload)
    return {
        "structured_response": validated.model_dump(),
        "node_log": _log(state, "structured_response"),
    }
