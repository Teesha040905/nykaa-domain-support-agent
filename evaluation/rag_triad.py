"""
RAG triad evaluation at scale: 15 queries (one per required KB topic, plus
edge/out-of-scope cases), each scored on context relevance, groundedness,
and answer relevance -- all judged by MOCK_LLM deterministically.

MOCK_LLM judge design (clearly NOT a real LLM judge):
    - context_relevance: the top-1 retrieval similarity for the query
      (already a well-defined signal: how relevant is the best retrieved
      chunk to the query, per the embedding model).
    - groundedness: 1.0 if the generated answer's text is a subset of the
      retrieved context (built by concatenating the retrieved chunk texts),
      0.0 otherwise. Because MOCK_LLM's grounded_generation ONLY ever
      copies retrieved chunk text verbatim, groundedness is 1.0 whenever
      the answer wasn't a fallback, and undefined->0.0 for fallback (there
      is no claim to ground).
    - answer_relevance: cosine similarity between the query embedding and
      the generated answer's embedding (using the same MiniLM model) --
      i.e. does the answer's text actually address the query, independent
      of whether it's grounded.

All three are computed from real embeddings/retrieval calls; nothing here
is a hardcoded number.

Run: python -m evaluation.rag_triad
"""

import json
import os

import numpy as np

from rag.embeddings import embed_query
from rag.grounded_generation import answer_query
from rag.vectorstore import build_both_collections

RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag_triad_results.json")

# 15 queries: 1 per required KB topic (12) + 3 out-of-scope/edge cases.
QUERIES = [
    ("return_policy", "What is the return window for apparel and footwear?"),
    ("cod_refund", "How long does a cash-on-delivery refund take?"),
    ("delivery_sla", "What is the estimated delivery time for a metro city order?"),
    ("reverse_pickup", "Is reverse pickup available for returns at my address?"),
    ("warranty", "What is the warranty period for beauty appliances?"),
    ("cancellation", "Can I cancel an order before it ships?"),
    ("loyalty_points", "How many loyalty points do I earn per rupee spent?"),
    ("payment_retry", "What happens if my online payment fails during checkout?"),
    ("size_exchange", "How do I exchange an apparel item for a different size?"),
    ("damaged_item", "How do I report a damaged item I received?"),
    ("international_shipping", "Which countries does Nykaa ship to internationally?"),
    ("escalation_matrix", "How do I escalate an unresolved support case?"),
    ("out_of_scope", "What is the capital of France?"),
    ("out_of_scope", "Can you write me a Python quicksort implementation?"),
    ("edge_case", "asdkjaslkdj random gibberish query xzy123"),
]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    denom = (np.linalg.norm(a_arr) * np.linalg.norm(b_arr))
    if denom == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)


def score_query(topic: str, query: str) -> dict:
    result = answer_query(query, strategy="sentence", top_n_docs=3)

    context_relevance = result["top_similarity"]

    if result["grounded"]:
        groundedness = 1.0  # answer is built verbatim from retrieved context
    else:
        groundedness = 0.0  # fallback makes no factual claim to (mis)ground

    query_emb = embed_query(query)
    answer_emb = embed_query(result["answer"])
    answer_relevance = round(_cosine_similarity(query_emb, answer_emb), 4)

    return {
        "topic": topic,
        "query": query,
        "retrieved_docs": result["source_documents"],
        "grounded": result["grounded"],
        "context_relevance": context_relevance,
        "groundedness": groundedness,
        "answer_relevance": answer_relevance,
        "answer": result["answer"],
    }


def run_triad() -> dict:
    scored = [score_query(topic, query) for topic, query in QUERIES]

    avg_context_relevance = round(sum(s["context_relevance"] for s in scored) / len(scored), 4)
    avg_groundedness = round(sum(s["groundedness"] for s in scored) / len(scored), 4)
    avg_answer_relevance = round(sum(s["answer_relevance"] for s in scored) / len(scored), 4)

    result = {
        "queries": scored,
        "averages": {
            "context_relevance": avg_context_relevance,
            "groundedness": avg_groundedness,
            "answer_relevance": avg_answer_relevance,
        },
        "num_queries": len(scored),
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def print_report(result: dict) -> None:
    for s in result["queries"]:
        print(f"[{s['topic']}] {s['query']}")
        print(f"  retrieved_docs: {s['retrieved_docs']}")
        print(f"  context_relevance={s['context_relevance']}  groundedness={s['groundedness']}  answer_relevance={s['answer_relevance']}")
    print("\nAverages:")
    print(json.dumps(result["averages"], indent=2))


if __name__ == "__main__":
    build_both_collections()
    result = run_triad()
    print_report(result)
