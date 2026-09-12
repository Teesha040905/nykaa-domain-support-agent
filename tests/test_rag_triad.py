import pytest

from rag.vectorstore import build_both_collections
from evaluation.rag_triad import QUERIES, run_triad


@pytest.fixture(scope="module", autouse=True)
def ensure_collections_built():
    build_both_collections()


def test_has_15_queries():
    assert len(QUERIES) == 15


def test_all_12_kb_topics_represented():
    required_topics = {
        "return_policy", "cod_refund", "delivery_sla", "reverse_pickup",
        "warranty", "cancellation", "loyalty_points", "payment_retry",
        "size_exchange", "damaged_item", "international_shipping",
        "escalation_matrix",
    }
    topics = {topic for topic, _ in QUERIES}
    assert required_topics.issubset(topics)


def test_at_least_2_out_of_scope_queries():
    out_of_scope_count = sum(1 for topic, _ in QUERIES if topic in ("out_of_scope", "edge_case"))
    assert out_of_scope_count >= 2


def test_run_triad_scores_all_queries_with_valid_ranges():
    result = run_triad()
    assert result["num_queries"] == 15
    for q in result["queries"]:
        assert -1.0 <= q["context_relevance"] <= 1.0
        assert q["groundedness"] in (0.0, 1.0)
        assert -1.0 <= q["answer_relevance"] <= 1.0
    for avg in result["averages"].values():
        assert -1.0 <= avg <= 1.0


def test_out_of_scope_queries_score_ungrounded():
    result = run_triad()
    for q in result["queries"]:
        if q["topic"] in ("out_of_scope", "edge_case"):
            assert q["grounded"] is False
            assert q["groundedness"] == 0.0
