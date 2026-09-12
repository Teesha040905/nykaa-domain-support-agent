"""
Demonstrates LangGraph SQLite checkpointing (Task 15):

  1. Compile the agent graph with a SqliteSaver checkpointer and
     interrupt_before=["rag_node", "order_tool_node"], so execution
     deliberately stops right after input_guard + intent_router.
  2. Invoke on a fixed thread_id -- graph pauses at the interrupt point.
  3. Print the node-execution counters (proving exactly input_guard and
     intent_router ran once each).
  4. Resume execution on the SAME thread_id by invoking with `None` as
     input -- LangGraph loads the checkpointed state and continues.
  5. Print the counters again -- input_guard/intent_router counts must be
     UNCHANGED (not re-executed), while the downstream nodes now show
     count=1 for the first time.

Run: python -m resilience.checkpoint
"""

import json
import os

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END

from agent.state import AgentState
from agent.nodes import (
    input_guard_node,
    intent_router_node,
    route_by_intent,
    rag_node,
    order_tool_node,
    output_guard_node,
    structured_response_node,
)
from rag.vectorstore import build_both_collections

CHECKPOINT_DB_PATH = os.environ.get(
    "CHECKPOINT_DB_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints.sqlite"),
)

# Real execution counters, incremented by the wrapped node functions
# themselves -- NOT derived from state, so this proves actual re-execution
# (or its absence) rather than merely inspecting logged state.
EXECUTION_COUNTS: dict[str, int] = {}


def _count(node_name: str, fn):
    def wrapped(state):
        EXECUTION_COUNTS[node_name] = EXECUTION_COUNTS.get(node_name, 0) + 1
        return fn(state)
    wrapped.__name__ = f"counted_{node_name}"
    return wrapped


def build_instrumented_graph(checkpointer):
    graph = StateGraph(AgentState)

    graph.add_node("input_guard", _count("input_guard", input_guard_node))
    graph.add_node("intent_router", _count("intent_router", intent_router_node))
    graph.add_node("rag_node", _count("rag_node", rag_node))
    graph.add_node("order_tool_node", _count("order_tool_node", order_tool_node))
    graph.add_node("output_guard", _count("output_guard", output_guard_node))
    graph.add_node("structured_response", _count("structured_response", structured_response_node))

    graph.add_edge(START, "input_guard")
    graph.add_edge("input_guard", "intent_router")
    graph.add_conditional_edges(
        "intent_router",
        route_by_intent,
        {"policy": "rag_node", "order_status": "order_tool_node", "fallback": "output_guard"},
    )
    graph.add_edge("rag_node", "output_guard")
    graph.add_edge("order_tool_node", "output_guard")
    graph.add_edge("output_guard", "structured_response")
    graph.add_edge("structured_response", END)

    return graph.compile(checkpointer=checkpointer, interrupt_before=["rag_node", "order_tool_node"])


def demonstrate_checkpoint_resume() -> dict:
    build_both_collections()
    EXECUTION_COUNTS.clear()

    # Fresh checkpoint DB file for a clean, reproducible demonstration.
    if os.path.exists(CHECKPOINT_DB_PATH):
        os.remove(CHECKPOINT_DB_PATH)

    evidence = {"steps": []}
    thread_id = "checkpoint-demo-thread"
    config = {"configurable": {"thread_id": thread_id}}

    with SqliteSaver.from_conn_string(CHECKPOINT_DB_PATH) as checkpointer:
        app = build_instrumented_graph(checkpointer)

        # Step 1: start execution -- it will run input_guard + intent_router,
        # then pause because rag_node is in interrupt_before.
        import time

        initial_state = {
            "thread_id": thread_id,
            "trace_id": thread_id,
            "started_at": time.monotonic(),
            "raw_query": "What is the return policy?",
            "node_log": [],
        }
        state_after_interrupt = app.invoke(initial_state, config=config)
        evidence["steps"].append({
            "step": "before_interruption",
            "node_log_so_far": state_after_interrupt.get("node_log", []),
            "execution_counts": dict(EXECUTION_COUNTS),
        })

        # Step 2: inspect the persisted checkpoint state directly from SQLite.
        checkpoint_tuple = checkpointer.get_tuple(config)
        evidence["steps"].append({
            "step": "checkpoint_state_inspected",
            "checkpoint_exists": checkpoint_tuple is not None,
            "next_nodes_pending": list(checkpoint_tuple.metadata.get("writes", {}) or {}) if checkpoint_tuple else [],
        })

        counts_before_resume = dict(EXECUTION_COUNTS)

        # Step 3: resume on the SAME thread_id by invoking with None input --
        # LangGraph loads state from the checkpoint and continues from where
        # it left off (does NOT re-run input_guard/intent_router).
        final_state = app.invoke(None, config=config)
        evidence["steps"].append({
            "step": "after_resume",
            "node_log_final": final_state.get("node_log", []),
            "execution_counts": dict(EXECUTION_COUNTS),
            "structured_response": final_state.get("structured_response"),
        })

        evidence["counts_before_resume"] = counts_before_resume
        evidence["counts_after_resume"] = dict(EXECUTION_COUNTS)
        evidence["nodes_not_re_executed"] = [
            node for node in ("input_guard", "intent_router")
            if counts_before_resume.get(node) == EXECUTION_COUNTS.get(node)
        ]

    return evidence


if __name__ == "__main__":
    evidence = demonstrate_checkpoint_resume()
    print(json.dumps(evidence, indent=2))
