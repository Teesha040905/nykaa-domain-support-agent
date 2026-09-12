r"""
LangGraph orchestration:

START -> input_guard -> intent_router --(conditional)--> rag_node | order_tool_node | (fallback)
                                                                  \        /
                                                                output_guard
                                                                |
                                                        structured_response
                                                                |
                                                              END

The conditional edge (route_by_intent) is the genuine routing decision:
policy questions go to rag_node, order-status questions go to
order_tool_node, and blocked (prompt-injection) inputs skip straight to
output_guard/structured_response.
"""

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


def build_graph(checkpointer=None):
    graph = StateGraph(AgentState)

    graph.add_node("input_guard", input_guard_node)
    graph.add_node("intent_router", intent_router_node)
    graph.add_node("rag_node", rag_node)
    graph.add_node("order_tool_node", order_tool_node)
    graph.add_node("output_guard", output_guard_node)
    graph.add_node("structured_response", structured_response_node)

    graph.add_edge(START, "input_guard")
    graph.add_edge("input_guard", "intent_router")

    graph.add_conditional_edges(
        "intent_router",
        route_by_intent,
        {
            "policy": "rag_node",
            "order_status": "order_tool_node",
            "fallback": "output_guard",
        },
    )

    graph.add_edge("rag_node", "output_guard")
    graph.add_edge("order_tool_node", "output_guard")
    graph.add_edge("output_guard", "structured_response")
    graph.add_edge("structured_response", END)

    return graph.compile(checkpointer=checkpointer)


def run_query(query: str, thread_id: str = "demo-thread", trace_id: str | None = None) -> dict:
    import time

    app = build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "thread_id": thread_id,
        "trace_id": trace_id or thread_id,
        "started_at": time.monotonic(),  # drives the global timeout check in rag_node/order_tool_node
        "raw_query": query,
        "node_log": [],
    }
    final_state = app.invoke(initial_state, config=config)
    return final_state


def run_conversation_turn(query: str, thread_id: str, memory) -> dict:
    """
    Run one turn of a multi-turn conversation. Prior user turns for this
    thread_id are prepended to the query so follow-up questions like "What
    about Beauty?" carry context from the previous turn. Each turn is
    persisted to `memory` (an agent.memory.ConversationMemory instance).
    """
    history = memory.get_history(thread_id)
    prior_user_turns = [t["content"] for t in history if t["role"] == "user"]

    context_query = f"{prior_user_turns[-1]} {query}" if prior_user_turns else query

    state = run_query(context_query, thread_id=thread_id, trace_id=thread_id)

    memory.append_turn(thread_id, "user", query)
    memory.append_turn(thread_id, "assistant", state["structured_response"]["answer"])

    return state


if __name__ == "__main__":
    import json

    for q in [
        "What is the return window for apparel?",
        "What is the status of order ORD0001?",
    ]:
        state = run_query(q)
        print(f"\nQuery: {q}")
        print(f"Node execution order: {state['node_log']}")
        print(json.dumps(state["structured_response"], indent=2))
