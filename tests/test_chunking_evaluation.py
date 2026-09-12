import pytest

from rag.vectorstore import build_both_collections
from rag.evaluation import evaluate_strategy, precision_recall_at_k, GOLDEN_QUERIES


@pytest.fixture(scope="module", autouse=True)
def ensure_collections_built():
    build_both_collections()


def test_at_least_5_golden_queries():
    assert len(GOLDEN_QUERIES) >= 5


def test_precision_recall_arithmetic():
    scored = precision_recall_at_k(
        retrieved_docs=["a", "b", "c"],
        relevant_docs=["a", "b"],
    )
    assert scored["intersection"] == ["a", "b"]
    assert scored["precision_at_3"] == pytest.approx(2 / 3, abs=1e-3)
    assert scored["recall_at_3"] == pytest.approx(1.0)


def test_evaluate_strategy_returns_averages_in_range():
    for strategy in ("fixed_overlap", "sentence"):
        result = evaluate_strategy(strategy)
        assert 0.0 <= result["average_precision_at_3"] <= 1.0
        assert 0.0 <= result["average_recall_at_3"] <= 1.0
        assert len(result["per_query"]) == len(GOLDEN_QUERIES)


def test_retrieved_docs_deduplicated_per_query():
    result = evaluate_strategy("sentence")
    for q in result["per_query"]:
        assert len(q["retrieved"]) == len(set(q["retrieved"]))
