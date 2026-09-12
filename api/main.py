"""
FastAPI app exposing:
    POST /ask           -- ask a policy or order-status question
    POST /add-document   -- add a new document to the knowledge base

Run: uvicorn api.main:app --reload
"""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from agent.graph import run_query
from agent.guardrails import mask_pii
from agent.memory import ConversationMemory
from api.logging_utils import log_request, new_trace_id
from api.models import AskRequest, AskResponse, AddDocumentRequest, AddDocumentResponse
from rag.vectorstore import add_document_to_collections, build_both_collections


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Build (or rebuild) both Chroma collections so /ask works from a clean start.
    build_both_collections()
    yield


app = FastAPI(title="Nykaa Domain Support Agent", version="1.0.0", lifespan=lifespan)

memory = ConversationMemory()


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    trace_id = new_trace_id()
    start = time.perf_counter()

    mask_result = mask_pii(request.question)

    try:
        state = run_query(mask_result["masked_text"], thread_id=request.thread_id, trace_id=trace_id)
        response_payload = state["structured_response"]

        memory.append_turn(request.thread_id, "user", request.question)
        memory.append_turn(request.thread_id, "assistant", response_payload["answer"])

        latency_ms = (time.perf_counter() - start) * 1000
        log_request(
            trace_id=trace_id,
            request_type="ask",
            latency_ms=latency_ms,
            status="ok",
            masked_query=mask_result["masked_text"],
            metadata={"thread_id": request.thread_id, "intent": response_payload["intent"]},
        )

        return AskResponse(**response_payload)
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        log_request(
            trace_id=trace_id,
            request_type="ask",
            latency_ms=latency_ms,
            status="error",
            masked_query=mask_result["masked_text"],
            metadata={"thread_id": request.thread_id, "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail="Internal error processing the request") from exc


@app.post("/add-document", response_model=AddDocumentResponse)
def add_document(request: AddDocumentRequest):
    trace_id = new_trace_id()
    start = time.perf_counter()

    try:
        counts = add_document_to_collections(request.doc_id, request.title, request.body)
        latency_ms = (time.perf_counter() - start) * 1000
        log_request(
            trace_id=trace_id,
            request_type="add_document",
            latency_ms=latency_ms,
            status="ok",
            masked_query=f"[doc_id={request.doc_id}]",
            metadata={"chunks_indexed": counts},
        )
        return AddDocumentResponse(status="indexed", doc_id=request.doc_id, chunks_indexed=counts)
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        log_request(
            trace_id=trace_id,
            request_type="add_document",
            latency_ms=latency_ms,
            status="error",
            masked_query=f"[doc_id={request.doc_id}]",
            metadata={"error": str(exc)},
        )
        raise HTTPException(status_code=400, detail="Failed to index document") from exc


@app.get("/health")
def health():
    return {"status": "ok"}
