"""
Precision@3 / Recall@3 evaluation comparing the two chunking strategies.

Evaluation happens at DOCUMENT level: chunks retrieved for a query are
mapped back to their parent document, deduplicated (retrieve_dedup_by_document
already picks the single best-scoring chunk per parent document), and only
then compared against the golden relevant-document set for that query.

Run: python -m rag.evaluation
"""

import json
import os

from rag.retrieval import retrieve_dedup_by_document

RESULTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "evaluation",
    "chunking_evaluation.json",
)

# Golden query -> relevant parent document ids. Hand-authored against the
# actual KB content in knowledge_base/*.txt (see DOCUMENT_ID headers).
#
# Covers all 12 required KB topics (one dedicated query each) plus several
# genuinely multi-relevant-document queries, so Precision@3 has room to
# actually differentiate the two chunking strategies instead of being
# capped at the same value for both (a 7-query, mostly-single-relevant-doc
# set was tried first and produced an exact tie between strategies --
# see README section 15 for that history).
GOLDEN_QUERIES = [
    {
        "query": "What is the return window for apparel and footwear?",
        "relevant_docs": ["return_policy", "size_exchange"],
    },
    {
        "query": "How long does a COD refund take to reach my bank account?",
        "relevant_docs": ["cod_refund"],
    },
    {
        "query": "What is the estimated delivery time for a metro city order?",
        "relevant_docs": ["delivery_sla"],
    },
    {
        "query": "Is reverse pickup available for returns at my address?",
        "relevant_docs": ["reverse_pickup"],
    },
    {
        "query": "What is the warranty period for electronics accessories?",
        "relevant_docs": ["warranty"],
    },
    {
        "query": "Can I cancel my order after it has been shipped?",
        "relevant_docs": ["cancellation"],
    },
    {
        "query": "When do my loyalty points expire?",
        "relevant_docs": ["loyalty_points"],
    },
    {
        "query": "What happens if my online payment fails at checkout?",
        "relevant_docs": ["payment_retry"],
    },
    {
        "query": "How do I exchange an apparel item for a different size?",
        "relevant_docs": ["size_exchange", "return_policy"],
    },
    {
        "query": "What should I do if I receive a damaged item?",
        "relevant_docs": ["damaged_item"],
    },
    {
        "query": "Which countries can Nykaa ship products to internationally?",
        "relevant_docs": ["international_shipping"],
    },
    {
        "query": "How do I escalate an unresolved support case to a specialist?",
        "relevant_docs": ["escalation_matrix"],
    },
    {
        "query": "My payment failed but I was charged and now I want a refund, what happens?",
        "relevant_docs": ["payment_retry", "cod_refund"],
    },
    {
        "query": "Can I cancel my order and will I get my loyalty points back?",
        "relevant_docs": ["cancellation", "loyalty_points"],
    },
    {
        "query": "If a courier can't reach my address for return pickup, can I still get a refund?",
        "relevant_docs": ["reverse_pickup", "cod_refund"],
    },
]


def precision_recall_at_k(retrieved_docs: list[str], relevant_docs: list[str]) -> dict:
    retrieved_set = set(retrieved_docs)
    relevant_set = set(relevant_docs)
    intersection = retrieved_set & relevant_set

    precision = len(intersection) / len(retrieved_set) if retrieved_set else 0.0
    recall = len(intersection) / len(relevant_set) if relevant_set else 0.0

    return {
        "retrieved": sorted(retrieved_set),
        "relevant": sorted(relevant_set),
        "intersection": sorted(intersection),
        "precision_at_3": round(precision, 4),
        "recall_at_3": round(recall, 4),
    }


def evaluate_strategy(strategy: str, top_n_docs: int = 3) -> dict:
    per_query = []
    for item in GOLDEN_QUERIES:
        hits = retrieve_dedup_by_document(item["query"], strategy, top_k_chunks=10, top_n_docs=top_n_docs)
        retrieved_docs = [h.parent_doc_id for h in hits]
        scored = precision_recall_at_k(retrieved_docs, item["relevant_docs"])
        scored["query"] = item["query"]
        per_query.append(scored)

    avg_precision = round(sum(q["precision_at_3"] for q in per_query) / len(per_query), 4)
    avg_recall = round(sum(q["recall_at_3"] for q in per_query) / len(per_query), 4)

    return {
        "strategy": strategy,
        "per_query": per_query,
        "average_precision_at_3": avg_precision,
        "average_recall_at_3": avg_recall,
    }


def run_evaluation() -> dict:
    fixed_result = evaluate_strategy("fixed_overlap")
    sentence_result = evaluate_strategy("sentence")

    if sentence_result["average_precision_at_3"] > fixed_result["average_precision_at_3"]:
        better = "sentence"
    elif fixed_result["average_precision_at_3"] > sentence_result["average_precision_at_3"]:
        better = "fixed_overlap"
    else:
        better = "sentence" if sentence_result["average_recall_at_3"] >= fixed_result["average_recall_at_3"] else "fixed_overlap"

    result = {
        "fixed_overlap": fixed_result,
        "sentence": sentence_result,
        "recommended_strategy": better,
    }

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def print_report(result: dict) -> None:
    for strategy_key in ("fixed_overlap", "sentence"):
        r = result[strategy_key]
        print(f"\n=== Strategy: {strategy_key} ===")
        for q in r["per_query"]:
            print(f"Query: {q['query']}")
            print(f"  Relevant:     {q['relevant']}")
            print(f"  Retrieved:    {q['retrieved']}")
            print(f"  Intersection: {q['intersection']}")
            print(f"  Precision@3 = |intersection|/|retrieved| = {len(q['intersection'])}/{len(q['retrieved'])} = {q['precision_at_3']}")
            print(f"  Recall@3    = |intersection|/|relevant|  = {len(q['intersection'])}/{len(q['relevant'])} = {q['recall_at_3']}")
        print(f"Average Precision@3: {r['average_precision_at_3']}")
        print(f"Average Recall@3:    {r['average_recall_at_3']}")

    print(f"\nRecommended strategy: {result['recommended_strategy']}")


if __name__ == "__main__":
    result = run_evaluation()
    print_report(result)
