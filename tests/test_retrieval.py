import pytest

from rag.vectorstore import build_both_collections
from rag.retrieval import retrieve, retrieve_dedup_by_document


@pytest.fixture(scope="module", autouse=True)
def ensure_collections_built():
    build_both_collections()


@pytest.mark.parametrize("strategy", ["fixed_overlap", "sentence"])
def test_retrieve_returns_top_k(strategy):
    hits = retrieve("What is the return window for apparel?", strategy, top_k=3)
    assert len(hits) == 3
    for h in hits:
        assert -1.0 <= h.similarity <= 1.0
        assert h.text
        assert h.parent_doc_id


@pytest.mark.parametrize("strategy", ["fixed_overlap", "sentence"])
def test_retrieve_relevant_query_hits_correct_document(strategy):
    hits = retrieve("How long does a COD refund take?", strategy, top_k=3)
    top_doc_ids = {h.parent_doc_id for h in hits}
    assert "cod_refund" in top_doc_ids


@pytest.mark.parametrize("strategy", ["fixed_overlap", "sentence"])
def test_results_sorted_by_similarity_descending(strategy):
    hits = retrieve("warranty claim process", strategy, top_k=5)
    similarities = [h.similarity for h in hits]
    assert similarities == sorted(similarities, reverse=True)


def test_dedup_by_document_returns_unique_parent_docs():
    hits = retrieve_dedup_by_document("delivery delay shipping", "fixed_overlap", top_k_chunks=10, top_n_docs=3)
    parent_ids = [h.parent_doc_id for h in hits]
    assert len(parent_ids) == len(set(parent_ids))
