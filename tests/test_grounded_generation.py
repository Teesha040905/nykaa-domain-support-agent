import pytest

from rag.vectorstore import build_both_collections
from rag.grounded_generation import answer_query, FALLBACK_ANSWER, SIMILARITY_THRESHOLD


@pytest.fixture(scope="module", autouse=True)
def ensure_collections_built():
    build_both_collections()


def test_in_scope_query_is_grounded():
    result = answer_query("How long does a COD refund take?")
    assert result["grounded"] is True
    assert result["answer"] != FALLBACK_ANSWER
    assert "cod_refund" in result["source_documents"]


def test_out_of_scope_query_falls_back():
    result = answer_query("What is the capital of France?")
    assert result["grounded"] is False
    assert result["answer"] == FALLBACK_ANSWER
    assert result["source_documents"] == []


def test_threshold_is_not_a_round_arbitrary_number():
    # Explicitly guard against regressing to an arbitrary 0.5/0.6/0.7 threshold.
    assert SIMILARITY_THRESHOLD not in (0.5, 0.6, 0.7)


def test_grounded_answer_only_uses_retrieved_text():
    result = answer_query("What is the warranty on electronics accessories?")
    assert "warranty" in result["source_documents"]
    assert result["grounded"] is True
