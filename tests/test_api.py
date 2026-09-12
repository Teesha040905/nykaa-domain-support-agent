import os

import pytest
from fastapi.testclient import TestClient

from rag.chunking import KB_DIR
from rag.vectorstore import build_both_collections


@pytest.fixture(scope="module", autouse=True)
def ensure_collections_built():
    build_both_collections()


@pytest.fixture(scope="module")
def client():
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ask_policy_question(client):
    resp = client.post("/ask", json={"question": "What is the return policy?", "thread_id": "api-test-1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "policy"
    assert body["grounded"] is True
    assert "answer" in body


def test_ask_order_status_question(client):
    resp = client.post("/ask", json={"question": "What is the status of order ORD0001?", "thread_id": "api-test-2"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "order_status"
    assert body["order"]["record_id"] == "ORD0001"


def test_ask_out_of_scope_question_falls_back(client):
    resp = client.post("/ask", json={"question": "What is the capital of France?", "thread_id": "api-test-3"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["grounded"] is False


def test_ask_rejects_empty_question(client):
    resp = client.post("/ask", json={"question": "", "thread_id": "api-test-4"})
    assert resp.status_code == 422


def test_add_document(client):
    doc_id = "test_doc_gift_cards"
    persisted_path = os.path.join(KB_DIR, f"{doc_id}.txt")
    try:
        resp = client.post("/add-document", json={
            "doc_id": doc_id,
            "title": "Gift Card Policy",
            "body": "Gift cards are valid for 24 months from date of purchase. Gift cards cannot be redeemed for cash.",
        })
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "indexed"
        assert body["chunks_indexed"]["fixed_overlap"] >= 1
        assert body["chunks_indexed"]["sentence"] >= 1

        # Proves the fix for the "added docs vanish on rebuild" gap: the
        # document must actually be persisted to knowledge_base/ so a full
        # `python -m rag.vectorstore` rebuild would still include it.
        assert os.path.exists(persisted_path)
        persisted_content = open(persisted_path, encoding="utf-8").read()
        assert "DOCUMENT_ID: test_doc_gift_cards" in persisted_content
        assert "Gift cards are valid for 24 months" in persisted_content
    finally:
        # Clean up so repeated test runs don't leave test artifacts in the
        # real knowledge_base/ directory used by the rest of the project.
        if os.path.exists(persisted_path):
            os.remove(persisted_path)


def test_add_document_rejects_empty_body(client):
    resp = client.post("/add-document", json={"doc_id": "bad", "title": "x", "body": ""})
    assert resp.status_code == 422
