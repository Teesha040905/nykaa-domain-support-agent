"""
Document loading and two chunking strategies for the knowledge base.

Strategy A (fixed-size overlap): splits the raw document text into
fixed-size character windows with a fixed overlap between consecutive
windows. Simple, strategy-agnostic to sentence boundaries.

Strategy B (sentence-based): splits the document into sentences using a
lightweight regex sentence splitter, then greedily groups consecutive
sentences into chunks up to a target character budget. Chunk boundaries
always fall on sentence boundaries.

Both strategies attach identical metadata fields so retrieval/evaluation
code can treat them uniformly:
    - source_document: the KB filename
    - parent_doc_id: the DOCUMENT_ID declared inside the file
    - chunk_id: strategy-scoped unique id "<parent_doc_id>__<index>"
    - strategy: "fixed_overlap" or "sentence"
"""

import glob
import os
import re
from dataclasses import dataclass

KB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "knowledge_base")

FIXED_CHUNK_SIZE = 220
FIXED_CHUNK_OVERLAP = 50
SENTENCE_CHUNK_CHAR_BUDGET = 220


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_document: str
    parent_doc_id: str
    strategy: str


def load_kb_documents(kb_dir: str = KB_DIR) -> list[dict]:
    """Load every .txt file in the knowledge base, parsing DOCUMENT_ID/TITLE header."""
    docs = []
    for path in sorted(glob.glob(os.path.join(kb_dir, "*.txt"))):
        raw = open(path, encoding="utf-8").read().strip()
        lines = raw.splitlines()
        doc_id = lines[0].split(":", 1)[1].strip() if lines[0].startswith("DOCUMENT_ID:") else os.path.basename(path)
        title = lines[1].split(":", 1)[1].strip() if len(lines) > 1 and lines[1].startswith("TITLE:") else ""
        body = "\n".join(lines[2:]).strip() if len(lines) > 2 else raw
        docs.append({
            "doc_id": doc_id,
            "title": title,
            "body": body,
            "source_document": os.path.basename(path),
        })
    return docs


def chunk_fixed_overlap(
    text: str,
    source_document: str,
    parent_doc_id: str,
    chunk_size: int = FIXED_CHUNK_SIZE,
    overlap: int = FIXED_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Strategy A: fixed-size character windows with overlap."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = text.strip()
    chunks: list[Chunk] = []
    start = 0
    index = 0
    step = chunk_size - overlap

    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(
                chunk_id=f"{parent_doc_id}__fixed__{index}",
                text=piece,
                source_document=source_document,
                parent_doc_id=parent_doc_id,
                strategy="fixed_overlap",
            ))
            index += 1
        if end == len(text):
            break
        start += step

    return chunks


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_sentence_based(
    text: str,
    source_document: str,
    parent_doc_id: str,
    char_budget: int = SENTENCE_CHUNK_CHAR_BUDGET,
) -> list[Chunk]:
    """Strategy B: greedily group consecutive sentences up to a char budget."""
    sentences = split_sentences(text)
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0
    index = 0

    def flush():
        nonlocal current, current_len, index
        if current:
            chunks.append(Chunk(
                chunk_id=f"{parent_doc_id}__sent__{index}",
                text=" ".join(current),
                source_document=source_document,
                parent_doc_id=parent_doc_id,
                strategy="sentence",
            ))
            index += 1
            current = []
            current_len = 0

    for sentence in sentences:
        if current_len + len(sentence) > char_budget and current:
            flush()
        current.append(sentence)
        current_len += len(sentence) + 1

    flush()
    return chunks


def build_all_chunks(strategy: str, kb_dir: str = KB_DIR) -> list[Chunk]:
    """Build chunks for every KB document using the requested strategy."""
    docs = load_kb_documents(kb_dir)
    all_chunks: list[Chunk] = []
    for doc in docs:
        if strategy == "fixed_overlap":
            chunks = chunk_fixed_overlap(doc["body"], doc["source_document"], doc["doc_id"])
        elif strategy == "sentence":
            chunks = chunk_sentence_based(doc["body"], doc["source_document"], doc["doc_id"])
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        all_chunks.extend(chunks)
    return all_chunks


if __name__ == "__main__":
    for strategy in ("fixed_overlap", "sentence"):
        chunks = build_all_chunks(strategy)
        print(f"Strategy={strategy}: {len(chunks)} chunks across {len(load_kb_documents())} documents")
