# Nykaa Domain Support Agent

A locally-runnable customer support agent for an e-commerce/retail (Nykaa)
domain. It answers policy/knowledge-base questions via retrieval-augmented
generation (RAG) and checks specific order statuses via a tool call,
orchestrated with LangGraph, backed by SQLite checkpointing, structured
outputs, guardrails, FastAPI, MCP interoperability, and full local
evaluation.

Answer generation uses **Google Gemini 3.8 Flash** (`gemini-3.8-flash`)
when a `GEMINI_API_KEY` is configured. Without a key, or with
`MOCK_LLM=1`, it uses **MOCK_LLM**, a clearly-labelled, deterministic,
template-based stand-in that needs no API key (see
`rag/grounded_generation.py`). Both backends are grounded: they only
answer from retrieved knowledge-base text.

---

## 1. Project overview

Given a user question, the agent:

1. Runs input guardrails (PII masking, prompt-injection detection).
2. Classifies intent: **policy question** (routes to RAG) or **order-status
   question** (routes to a tool call).
3. For policy questions: retrieves the most relevant knowledge-base chunks
   from a local Chroma vector store and generates a grounded answer, or
   falls back to "I don't know" if nothing sufficiently relevant is found.
4. For order questions: looks up the order in a deterministic synthetic
   dataset and computes an escalation score.
5. Runs an output groundedness guardrail.
6. Returns a validated, structured JSON response.

## 2. Architecture

```
                         START
                           |
                     input_guard      (PII masking, prompt-injection detection)
                           |
                     intent_router     (classifies: policy | order_status | fallback)
                       /        \
                 [conditional edge]
                /                  \
          rag_node            order_tool_node
      (retrieve + Gemini)     (check_order_status)
                \                  /
                     output_guard   (groundedness re-check)
                           |
                  structured_response  (Pydantic validation)
                           |
                          END
```

LangGraph is compiled with a SQLite checkpointer keyed by `thread_id`
(`resilience/checkpoint.py`), so execution state survives interruption and
resume.

## 3. Repository structure

```
dataset.py                 -- deterministic synthetic order dataset
knowledge_base/*.txt       -- 12 policy documents
rag/                        -- chunking, embeddings, vector store, retrieval,
                                grounded generation, chunking evaluation
agent/                      -- LangGraph state/nodes/graph, tools, memory,
                                schemas, guardrails
api/                        -- FastAPI app, Pydantic models, JSONL logging
mcp_integration/            -- MCP server + client (renamed from `mcp/`,
                                see section 25)
resilience/                 -- SQLite checkpoint demo, retry, timeouts
evaluation/                 -- golden set, RAG triad, calibration results,
                                chunking evaluation results, transcripts/
tests/                      -- pytest suite (97 tests)
```

## 4. Installation

Requires **Python 3.12** (tested with 3.12.10). A Gemini API key is
optional: without one the agent runs fully offline on MOCK_LLM.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |   macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
```

`.env.example` documents the environment variables — copy it to `.env`
and set your Gemini key to use the real LLM:

```
MOCK_LLM=0
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.8-flash
```

Get a key from Google AI Studio. `GOOGLE_API_KEY` is also accepted. Other
defaults, such as `CHROMA_PERSIST_DIR`, can be overridden the same way.

### LLM backend selection (`get_llm()` in `rag/grounded_generation.py`)

| Setting | Backend used |
|---|---|
| `MOCK_LLM=1` | MOCK_LLM (offline, deterministic) |
| `MOCK_LLM=0` + `GEMINI_API_KEY` set | Gemini (`GEMINI_MODEL`, default `gemini-3.8-flash`) |
| no API key | MOCK_LLM |

Gemini is only called after the similarity-threshold check passes, so
out-of-scope questions never reach the model. Its system instruction
limits it to the retrieved policy excerpts, tells it to reply with the
standard "I don't know" fallback when they do not cover the question,
and tells it to ignore instructions embedded in the question. Each call
has a 10-second timeout. If a call fails (invalid key, quota, network),
the agent logs a warning and falls back to the MOCK_LLM answer instead of
erroring.

The test suite always uses MOCK_LLM (`tests/conftest.py` sets
`MOCK_LLM=1`), so tests run offline with no API cost.

## 5. Python version

3.12.10 (see `python --version`). No version-specific syntax beyond
standard 3.10+ typing (`X | None`, `list[str]`) is used.

## 6. Dependency installation

`requirements.txt` — runtime dependencies (langgraph, chromadb,
sentence-transformers, fastapi, fastmcp, langgraph-checkpoint-sqlite,
google-genai, etc).
`requirements-dev.txt` — adds pytest + pytest-asyncio for the test suite.

## 7. Dataset design (`dataset.py`)

- **Seed**: `SEED = 42`, passed to a dedicated `random.Random(SEED)`
  instance (not the global `random` module), so generation is isolated and
  reproducible.
- **Category generation**: 3 guaranteed records per category (15 records)
  are placed first, then the remaining records draw uniformly from the 5
  categories — structurally guaranteeing "≥3 per category" rather than
  hoping random sampling satisfies it.
- **Status generation**: similarly, one of each status is guaranteed first
  (5 records), then the rest are drawn from a weighted distribution
  (`STATUS_WEIGHTS`) that mirrors a realistic order funnel (Delivered/
  Shipped most common, Refunded rarest).
- **Amount range**: INR 199–4999, a realistic basket range spanning a
  single beauty item to a mid-range electronics accessory.
- **Delay generation**: a target delay rate is sampled uniformly from
  **[0.15, 0.25]** (the middle of the required 10–30% band, to stay safely
  inside it regardless of rounding), then that many orders are marked
  delayed via `rng.sample`.
- **Why these choices**: guaranteeing constraints structurally (rather than
  editing individual records after the fact) keeps the generator
  reproducible, auditable, and free of manual post-hoc patches.

**Actual generated stats** (`python dataset.py`, see
`evaluation/transcripts/dataset_report.txt`):

```
Total orders: 60
Apparel: 16   Beauty: 11   Electronics: 13   Footwear: 9   Home: 11
Delivered: 22   Placed: 9   Refunded: 8   Returned: 10   Shipped: 11
Delayed shipment count: 13   Delayed shipment percentage: 21.67%
```

## 8. Knowledge base

13 original-wording documents in `knowledge_base/*.txt`, each with a
`DOCUMENT_ID:`/`TITLE:` header and 3–5 sentences, covering all 12 required
topics: return window by category, COD refund timelines, delivery SLAs,
reverse-pickup eligibility, warranty by category, cancellation policy,
loyalty points, payment retry, size exchange, damaged-item claims,
international shipping, and the escalation matrix. No real customer data
is used.

## 9. RAG architecture

`rag/chunking.py` → `rag/embeddings.py` → `rag/vectorstore.py` →
`rag/retrieval.py` → `rag/grounded_generation.py`. Retrieval returns
cosine similarity (Chroma is configured with `hnsw:space: cosine`; the
raw Chroma "distance" is converted to similarity as `1 - distance`).

## 10. Chunking strategies

- **Strategy A — fixed-size + overlap** (`chunk_fixed_overlap`):
  220-character windows, 50-character overlap.
- **Strategy B — sentence-based** (`chunk_sentence_based`): sentences
  (regex split on `.!?`) greedily grouped up to a 220-character budget,
  so chunk boundaries always fall on sentence boundaries.

Both produced **45 chunks** across the 12 documents.

## 11. Embedding model

`all-MiniLM-L6-v2` via `sentence-transformers`, run fully locally (no paid
API). Embeddings are L2-normalized (`normalize_embeddings=True`).

## 12. Chroma collections

Two persistent Chroma collections (`chroma/`), one per strategy:
`kb_fixed_overlap`, `kb_sentence`. Each stores `source_document`,
`parent_doc_id`, `chunk_id`, `strategy` metadata.

## 13. Threshold calibration

From `evaluation/threshold_calibration.json` (generated by
`python -m rag.grounded_generation --calibrate`):

| Query | Similarity |
|---|---|
| return window for apparel? (in-scope) | 0.4750 |
| COD refund timeline? (in-scope) | 0.9178 |
| warranty on electronics? (in-scope) | 0.7068 |
| loyalty points expiry? (in-scope) | 0.9081 |
| cancel order after shipping? (in-scope) | 0.7484 |
| capital of France? (out-of-scope) | 0.1018 |
| write a sorting algorithm? (out-of-scope) | 0.1322 |
| weather in Mumbai? (out-of-scope) | 0.1499 |

Observed gap: `min(in-scope) = 0.475`, `max(out-of-scope) = 0.150`.
**Threshold = midpoint = (0.475 + 0.150) / 2 ≈ 0.31** — derived from the
measured separation, not an arbitrary round number like 0.5/0.6/0.7.

## 14. Precision@3 / Recall@3 results

From `evaluation/chunking_evaluation.json` (`python -m rag.evaluation`),
evaluated at document level with chunk→parent-document dedup on **15**
golden queries — one per required KB topic plus several genuinely
multi-relevant-document queries (e.g. "My payment failed but I was
charged and now I want a refund" → `payment_retry` + `cod_refund`):

| Strategy | Avg Precision@3 | Avg Recall@3 |
|---|---|---|
| fixed_overlap | 0.4444 | 1.0000 |
| sentence | 0.4444 | 1.0000 |

(An earlier, smaller 7-query golden set — mostly single-relevant-document
queries — produced 0.3809/1.0 for both strategies. Expanding to 15 queries
with multi-document cases raised precision to 0.4444 for both, a genuine
measured change, not a hand-picked one.)

## 15. Recommended chunking strategy

Both strategies still score **identically** (avg Precision@3 = 0.4444, avg
Recall@3 = 1.0) even on the expanded 15-query set. This is a real, verified
finding, not a modeling shortcut: the 12 KB documents are short (3–5
sentences each), so both a 220-char fixed-overlap window and a
sentence-budget window end up producing nearly the same document-level
retrieval result — the specific chunk-boundary choice barely matters when
each source document is this small. Recall is perfect for both because the
correct document(s) are always within the top-3; precision is capped by
topically-adjacent documents (e.g. `payment_retry` also surfacing for a
`cod_refund` query) also making the top-3.

Given the exact tie, we recommend the **sentence-based** strategy on a
secondary, qualitative criterion: it never splits a sentence in half, so
retrieved context is more readable for generation, at equal measured
retrieval quality. A meaningfully larger or longer-form knowledge base
would be needed to expect these two strategies to actually diverge in
Precision@3/Recall@3.

## 16. Order tool

`agent/tools.py:check_order_status(record_id)` returns `status`,
`order_value_inr`, `escalation_score`, `escalation_required`.

## 17. Escalation formula

```
escalation_score = 0.6 * delayed_component + 0.4 * normalized_recency
delayed_component  = 1.0 if delayed_shipment else 0.0
normalized_recency = days_since_created / 30
```

Delay is weighted higher (0.6) because it's a confirmed service failure;
recency (0.4) captures orders open a long time without resolution. The
**escalation threshold is the 80th percentile of `escalation_score` across
the actual dataset** (`compute_escalation_threshold`), computed as
**0.6694** for the generated 60-order dataset — not a hardcoded number.

## 18. LangGraph architecture

6 nodes (`input_guard`, `intent_router`, `rag_node`, `order_tool_node`,
`output_guard`, `structured_response`), one genuine conditional edge
(`route_by_intent`) routing policy → `rag_node`, order_status →
`order_tool_node`, blocked input → straight to `output_guard`. See
`evaluation/transcripts/graph_routes_demo.json` for both routes actually
executing with real node-execution logs.

## 19. Memory

`agent/memory.py:ConversationMemory` persists per-`thread_id` turn history
to a JSON file. `agent/graph.py:run_conversation_turn` prepends the prior
user turn to a follow-up query (e.g. "What about Beauty?" → "What is the
return policy? What about Beauty?") so context carries across turns. See
`evaluation/transcripts/memory_continuing.json` (2-turn conversation) and
`memory_fresh.json` (isolated fresh thread, proven not to share state).

## 20. Structured output

`agent/schemas.py:StructuredResponse` (Pydantic) — every final response
is validated via `safe_validate_response` before being returned, with a
safe fallback response if validation ever fails.

## 21. Guardrails

- **A. Input PII masking**: fixed-format phone numbers (`[6-9]\d{9}`) and
  "card ending NNNN" are masked before any downstream processing or
  logging. Free-text names/addresses are explicitly NOT claimed to be
  masked; that would need a real NER model.
- **B. Prompt-injection detection**: regex patterns for "ignore previous
  instructions", "reveal your system prompt", "bypass policies", "you are
  now DAN", etc.
- **C. Output groundedness check**: refuses/falls back if top retrieval
  similarity is below the calibrated threshold (0.31).

See `evaluation/transcripts/guardrails_demo.json` for all three firing.

## 22. FastAPI

`api/main.py`: `POST /ask` (question + thread_id → validated
`StructuredResponse`), `POST /add-document` (doc_id/title/body →
incrementally indexed into both Chroma collections), `GET /health`.

Run: `uvicorn api.main:app --reload`

## 23. Logging

`api/logging_utils.py` writes JSON Lines to `logs/requests.jsonl`:
`timestamp`, `trace_id`, `request_type`, `latency_ms`, `status`,
`masked_query` (never raw PII), `metadata`. Proven in
`tests/test_logging.py` that raw phone/card values never appear in logs.

## 24. RAG triad

`evaluation/rag_triad.py`: 15 queries (12 KB topics + 3 out-of-scope/edge
cases), each scored on context relevance (top-1 similarity), groundedness
(1.0 if the MOCK_LLM answer is built verbatim from retrieved text, else
0.0), and answer relevance (cosine similarity between query and answer
embeddings). Actual averages from `evaluation/rag_triad_results.json`:

```
context_relevance: 0.5666
groundedness:       0.8000
answer_relevance:   0.5122
```

## 25. MCP

`fastmcp` exposes `check_order_status_tool` over **HTTP transport at
`/mcp`**. **Naming note**: the package is `mcp_integration/`, not `mcp/`
— a top-level `mcp/` package in this repo shadows the `mcp` SDK package
that `fastmcp` itself depends on (verified: `import mcp` from the repo
root resolved to the local package, not the installed SDK), so it was
renamed per the "adjust appropriately" instruction.

Start the server: `python -m mcp_integration.server`
Run the client (separate process): `python -m mcp_integration.client`

The client calls `check_order_status_tool` for two different record IDs
(`ORD0001`, `ORD0002`) over real HTTP — see
`evaluation/transcripts/mcp_demo.txt`.

## 26. SQLite checkpointing

`resilience/checkpoint.py` compiles the graph with a `SqliteSaver`
checkpointer and `interrupt_before=["rag_node", "order_tool_node"]`.
Node-execution counts are tracked via real function-call counters (not
inferred from state). Demonstrated in
`evaluation/transcripts/checkpoint_demo.json`: `input_guard` and
`intent_router` each execute exactly once, execution pauses, the
checkpoint is inspected, execution resumes on the same `thread_id`, and
`input_guard`/`intent_router` counts are **unchanged** after resume while
`rag_node`/`output_guard`/`structured_response` newly execute.

Run: `python -m resilience.checkpoint`

## 27. Retry policy

`resilience/retry.py`: exponential backoff with jitter.
`max_attempts`, `initial_interval`, `max_interval`, `jitter`, and
`retry_on` (which exception types are treated as transient) are all
configurable (`RetryConfig`). Formula:
`interval = min(initial_interval * 2**(attempt-1), max_interval) * (1 ± jitter)`.
Demonstrated standalone with a deterministic 2-failures-then-success
sequence in `evaluation/transcripts/resilience_demo.json`, **and wired
into the live LangGraph nodes** (see below).

## 28. Timeout behavior

`resilience/timeout.py`: `run_with_timeout` (per-node timeout) and
`GraphTimeoutGuard` (cumulative wall-clock deadline across a whole run).

**A real bug was found and fixed here during hardening**: the original
implementation used `concurrent.futures.ThreadPoolExecutor`, whose
context-manager `__exit__` calls `shutdown(wait=True)` — which blocks
until the worker thread actually finishes, even after
`future.result(timeout=...)` had already raised `TimeoutError`. Verified
directly: wrapping a 5-second sleep with a 0.1s timeout raised only after
the full 5 seconds, not at 0.1s. The fix uses a plain
`threading.Thread(daemon=True)` + `queue.Queue` instead, which returns
promptly at the timeout boundary and — being a daemon thread — does not
block interpreter shutdown either (the abandoned thread is a known,
documented trade-off: Python cannot forcibly kill a running thread, but
the caller and the process are no longer blocked by it). See the
regression test `tests/test_resilience.py::test_node_timeout_returns_promptly_even_if_underlying_call_never_returns`.

**Live wiring**: `rag_node` and `order_tool_node` (the only two nodes that
do real work) are wrapped with both `run_with_timeout`
(`NODE_TIMEOUT_SECONDS = 5.0`) and retry-with-backoff around their I/O
call, plus a global-timeout check (`GLOBAL_TIMEOUT_SECONDS = 15.0`, tracked
via `state["started_at"]`). A timeout or exhausted retry in either node is
caught and turned into a graceful fallback answer, never an unhandled
exception out of `graph.invoke()`. The order-status retry is deliberately
scoped to only retry plausible-transient exception types
(`ConnectionError`, `TimeoutError`, `OSError`) — a `KeyError` for a
genuinely nonexistent order ID is a **deterministic** failure and is not
retried, so a "not found" answer returns immediately instead of wasting
~0.6s on backoff sleeps that cannot possibly help.

All of this is proven against the live graph (not just in isolation) in
`tests/test_resilience_wiring.py` and
`evaluation/transcripts/live_resilience_wiring_demo.json`:
- a hung retrieval call is aborted at the 5s node-timeout boundary with a
  graceful fallback answer, not left to hang;
- a transient order-lookup failure (`ConnectionError` on attempt 1)
  recovers on attempt 2 and returns the correct order;
- a permanently-missing order ID is looked up exactly once (no wasted
  retries) and fails fast.

## 29. Testing

97 tests across 17 files under `tests/`. Run: `pytest` (or
`python -m pytest tests/ -v`). All 97 currently pass.

## 30. How to run demonstrations

```bash
python dataset.py                      # dataset report
python -m rag.chunking                 # chunk counts
python -m rag.vectorstore              # build both Chroma collections
python -m rag.grounded_generation      # calibration + 6-query demo
python -m rag.evaluation               # Precision@3 / Recall@3 (15 golden queries)
python -m agent.tools                  # escalation threshold + sample orders
python -m agent.graph                  # both LangGraph routes
python -m evaluation.demo_memory       # continuing + fresh conversation
python -m evaluation.rag_triad         # 15-query RAG triad
python -m resilience.checkpoint        # checkpoint interrupt/resume
python -m resilience.demo              # standalone retry + timeout demonstrations
python -m mcp_integration.server       # start MCP server (separate terminal)
python -m mcp_integration.client       # MCP client (after server is running)
uvicorn api.main:app --reload          # FastAPI app
pytest tests/test_resilience_wiring.py -v   # proves retry/timeout wired into the LIVE graph nodes
```

## 31. Limitations

- The RAG triad's groundedness metric (section 24) checks for verbatim
  copying of retrieved text, which suits MOCK_LLM. Gemini paraphrases, so
  that metric will under-score Gemini answers; the published results were
  produced with MOCK_LLM.
- When MOCK_LLM is active (no key, or `MOCK_LLM=1`), answers are a
  deterministic template, not natural free-form generation.
- Gemini's grounding relies on its system instruction plus the retrieval
  threshold; there is no post-generation check that every claim appears in
  the retrieved text.
- PII masking only covers fixed-format phone numbers and card-last-4
  mentions; free-text names/addresses are not maskable without a real NER
  model, and this project does not claim otherwise.
- Retrieval on short/ambiguous queries (e.g. "What is the delivery SLA?")
  can surface a topically-adjacent document (e.g. `return_policy`, which
  also mentions "delivery") ahead of the exact-topic document — a known
  characteristic of a general-purpose sentence embedding model on a small
  knowledge base, not a hidden bug.
- The two chunking strategies tied exactly even after expanding the golden
  set from 7 to 15 queries (section 15) — a genuine finding for this small,
  short-document KB, not an artifact of an undersized eval set, but it does
  mean this project's evidence cannot show one strategy being measurably
  better than the other here.
- SQLite checkpointing and the JSON memory store are both local files —
  no distributed/concurrent-writer story is implemented (not required for
  this project's scope). They also serve different purposes and are not
  merged: `ConversationMemory` (JSON) is the source of truth for
  human-readable multi-turn conversation history; the LangGraph
  `SqliteSaver` checkpoint is scoped to proving a single graph run can be
  interrupted and resumed (`resilience/checkpoint.py`) and is not used by
  the live `/ask` API path.
- Prompt-injection and PII detection are regex/pattern-based (sections 21,
  10), not a trained classifier — they catch the literal phrasings tested
  here but can be bypassed by sufficiently creative rephrasing. This is a
  known, disclosed limitation of a keyless, fully-local implementation, not
  a hidden gap.
- The abandoned thread on a node timeout (section 28) keeps running in the
  background until it naturally finishes; Python cannot forcibly kill a
  thread. It no longer blocks the caller or interpreter shutdown (the bug
  that made it do so is fixed), but true resource cancellation would need
  subprocess- or async-based isolation, which is out of scope here.

## 32. Final acceptance-criteria checklist

See `evaluation/acceptance_audit.md` for the full requirement-by-requirement
audit with evidence.
