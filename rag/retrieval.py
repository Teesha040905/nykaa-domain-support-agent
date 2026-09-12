"""
Retrieval helpers over the Chroma collections built in vectorstore.py.

Chroma is configured with cosine space ("hnsw:space": "cosine"), and it
returns a "distance" per hit. For cosine space, Chroma's distance is
(1 - cosine_similarity), so we convert back to similarity here in one
place so the rest of the codebase always works with similarity in [-1, 1]
(practically [0, 1] for normalized sentence embeddings).
"""

from dataclasses import dataclass

from rag.embeddings import embed_query
from rag.vectorstore import get_collection


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source_document: str
    parent_doc_id: str
    strategy: str
    similarity: float


def retrieve(query: str, strategy: str, top_k: int = 3) -> list[RetrievedChunk]:
    collection = get_collection(strategy)
    query_embedding = embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    hits: list[RetrievedChunk] = []
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    for i in range(len(ids)):
        similarity = 1.0 - dists[i]
        hits.append(RetrievedChunk(
            chunk_id=ids[i],
            text=docs[i],
            source_document=metas[i]["source_document"],
            parent_doc_id=metas[i]["parent_doc_id"],
            strategy=metas[i]["strategy"],
            similarity=similarity,
        ))
    return hits


def retrieve_dedup_by_document(query: str, strategy: str, top_k_chunks: int = 10, top_n_docs: int = 3) -> list[RetrievedChunk]:
    """Retrieve chunks, then dedupe to the best (highest-similarity) chunk per parent document."""
    hits = retrieve(query, strategy, top_k=top_k_chunks)
    best_per_doc: dict[str, RetrievedChunk] = {}
    for hit in hits:
        existing = best_per_doc.get(hit.parent_doc_id)
        if existing is None or hit.similarity > existing.similarity:
            best_per_doc[hit.parent_doc_id] = hit
    ranked = sorted(best_per_doc.values(), key=lambda h: h.similarity, reverse=True)
    return ranked[:top_n_docs]
