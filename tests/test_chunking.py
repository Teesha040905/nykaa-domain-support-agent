from rag.chunking import (
    load_kb_documents,
    chunk_fixed_overlap,
    chunk_sentence_based,
    build_all_chunks,
    split_sentences,
)


def test_loads_at_least_12_documents():
    docs = load_kb_documents()
    assert len(docs) >= 12


def test_required_topics_present():
    required = {
        "return_policy", "cod_refund", "delivery_sla", "reverse_pickup",
        "warranty", "cancellation", "loyalty_points", "payment_retry",
        "size_exchange", "damaged_item", "international_shipping",
        "escalation_matrix",
    }
    docs = load_kb_documents()
    doc_ids = {d["doc_id"] for d in docs}
    assert required.issubset(doc_ids)


def test_fixed_overlap_chunks_have_metadata():
    docs = load_kb_documents()
    doc = docs[0]
    chunks = chunk_fixed_overlap(doc["body"], doc["source_document"], doc["doc_id"])
    assert len(chunks) >= 1
    for c in chunks:
        assert c.strategy == "fixed_overlap"
        assert c.parent_doc_id == doc["doc_id"]
        assert c.source_document == doc["source_document"]
        assert c.text


def test_fixed_overlap_windows_actually_overlap():
    text = "A" * 500
    chunks = chunk_fixed_overlap(text, "src.txt", "doc1", chunk_size=100, overlap=20)
    assert len(chunks) > 1
    # consecutive windows should share overlapping content
    assert chunks[0].text[-20:] == chunks[1].text[:20]


def test_sentence_chunking_respects_sentence_boundaries():
    text = "First sentence here. Second sentence here. Third one."
    sentences = split_sentences(text)
    assert sentences == [
        "First sentence here.",
        "Second sentence here.",
        "Third one.",
    ]


def test_sentence_based_chunks_have_metadata():
    docs = load_kb_documents()
    doc = docs[0]
    chunks = chunk_sentence_based(doc["body"], doc["source_document"], doc["doc_id"])
    assert len(chunks) >= 1
    for c in chunks:
        assert c.strategy == "sentence"
        assert c.parent_doc_id == doc["doc_id"]


def test_build_all_chunks_covers_every_document():
    docs = load_kb_documents()
    for strategy in ("fixed_overlap", "sentence"):
        chunks = build_all_chunks(strategy)
        parent_ids = {c.parent_doc_id for c in chunks}
        assert parent_ids == {d["doc_id"] for d in docs}


def test_chunking_is_deterministic():
    a = build_all_chunks("fixed_overlap")
    b = build_all_chunks("fixed_overlap")
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert [c.text for c in a] == [c.text for c in b]
