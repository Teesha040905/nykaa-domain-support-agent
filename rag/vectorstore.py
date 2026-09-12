"""
ChromaDB persistent vector store setup: two separate collections, one per
chunking strategy, so retrieval quality can be compared apples-to-apples.

Collections:
    kb_fixed_overlap  -> chunks from chunk_fixed_overlap
    kb_sentence       -> chunks from chunk_sentence_based
"""

import os

import chromadb

from rag.chunking import Chunk, KB_DIR, build_all_chunks
from rag.embeddings import embed_texts

CHROMA_PERSIST_DIR = os.environ.get(
    "CHROMA_PERSIST_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma"),
)

COLLECTION_NAMES = {
    "fixed_overlap": "kb_fixed_overlap",
    "sentence": "kb_sentence",
}


def get_chroma_client() -> chromadb.ClientAPI:
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


def _reset_collection(client: chromadb.ClientAPI, name: str):
    try:
        client.delete_collection(name)
    except Exception:
        pass
    return client.create_collection(name=name, metadata={"hnsw:space": "cosine"})


def index_strategy(client: chromadb.ClientAPI, strategy: str) -> int:
    """Build chunks for `strategy`, embed them, and (re)populate its collection."""
    chunks: list[Chunk] = build_all_chunks(strategy)
    collection_name = COLLECTION_NAMES[strategy]
    collection = _reset_collection(client, collection_name)

    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)
    ids = [c.chunk_id for c in chunks]
    metadatas = [
        {
            "source_document": c.source_document,
            "parent_doc_id": c.parent_doc_id,
            "chunk_id": c.chunk_id,
            "strategy": c.strategy,
        }
        for c in chunks
    ]

    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return len(chunks)


def build_both_collections() -> dict:
    """Build/rebuild both Chroma collections. Returns chunk counts per strategy."""
    client = get_chroma_client()
    counts = {}
    for strategy in COLLECTION_NAMES:
        counts[strategy] = index_strategy(client, strategy)
    return counts


def get_collection(strategy: str):
    client = get_chroma_client()
    return client.get_collection(COLLECTION_NAMES[strategy])


def _persist_document_to_disk(doc_id: str, title: str, body: str) -> str:
    """
    Write the new document to knowledge_base/<doc_id>.txt in the same
    DOCUMENT_ID/TITLE header format load_kb_documents expects, so a later
    full rebuild (`python -m rag.vectorstore`) still includes it instead of
    silently losing anything added through the API.
    """
    safe_doc_id = "".join(c for c in doc_id if c.isalnum() or c in ("_", "-")) or "document"
    path = os.path.join(KB_DIR, f"{safe_doc_id}.txt")
    content = f"DOCUMENT_ID: {safe_doc_id}\nTITLE: {title or safe_doc_id}\n\n{body.strip()}\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def add_document_to_collections(
    doc_id: str, title: str, body: str, source_document: str | None = None, persist_to_disk: bool = True
) -> dict:
    """
    Incrementally add a new document's chunks to BOTH collections (used by
    the /add-document API endpoint), without rebuilding the whole index.
    Also persists the document to knowledge_base/ by default so it survives
    a future full rebuild -- pass persist_to_disk=False to skip that (e.g.
    for throwaway test documents).
    """
    from rag.chunking import chunk_fixed_overlap, chunk_sentence_based

    if persist_to_disk:
        _persist_document_to_disk(doc_id, title, body)

    source_document = source_document or f"{doc_id}.txt"
    client = get_chroma_client()
    counts = {}

    for strategy, chunk_fn in (
        ("fixed_overlap", chunk_fixed_overlap),
        ("sentence", chunk_sentence_based),
    ):
        chunks = chunk_fn(body, source_document, doc_id)
        if not chunks:
            counts[strategy] = 0
            continue
        collection = client.get_collection(COLLECTION_NAMES[strategy])
        texts = [c.text for c in chunks]
        embeddings = embed_texts(texts)
        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "source_document": c.source_document,
                "parent_doc_id": c.parent_doc_id,
                "chunk_id": c.chunk_id,
                "strategy": c.strategy,
            }
            for c in chunks
        ]
        collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        counts[strategy] = len(chunks)

    return counts


if __name__ == "__main__":
    counts = build_both_collections()
    for strategy, count in counts.items():
        print(f"Indexed {count} chunks into collection '{COLLECTION_NAMES[strategy]}'")
