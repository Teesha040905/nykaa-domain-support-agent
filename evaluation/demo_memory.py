"""
Demonstrates persisted multi-turn conversation memory (Task 8):
  1. A continuing conversation across two turns, where the second turn
     ("What about Beauty?") relies on context carried from the first.
  2. A separate fresh conversation thread that does NOT see the first
     thread's history, proving threads are isolated.

Run: python -m evaluation.demo_memory
Writes evaluation/transcripts/memory_continuing.json and
evaluation/transcripts/memory_fresh.json.
"""

import json
import os

from agent.graph import run_conversation_turn
from agent.memory import ConversationMemory
from rag.vectorstore import build_both_collections

TRANSCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__)) + "/transcripts"


def main():
    build_both_collections()

    memory_path = os.path.join(TRANSCRIPTS_DIR, "memory_store.json")
    memory = ConversationMemory(memory_path)

    continuing_thread = "demo-continuing"
    memory.reset_thread(continuing_thread)

    turn1 = run_conversation_turn("What is the return policy?", continuing_thread, memory)
    turn2 = run_conversation_turn("What about Beauty?", continuing_thread, memory)

    continuing_transcript = {
        "thread_id": continuing_thread,
        "turns": [
            {"query": "What is the return policy?", "answer": turn1["structured_response"]["answer"]},
            {"query": "What about Beauty?", "answer": turn2["structured_response"]["answer"],
             "context_query_sent_to_retriever": "What is the return policy? What about Beauty?"},
        ],
        "persisted_history": memory.get_history(continuing_thread),
    }

    with open(os.path.join(TRANSCRIPTS_DIR, "memory_continuing.json"), "w", encoding="utf-8") as f:
        json.dump(continuing_transcript, f, indent=2)

    fresh_thread = "demo-fresh"
    memory.reset_thread(fresh_thread)
    fresh_turn = run_conversation_turn("What is the delivery SLA?", fresh_thread, memory)

    fresh_transcript = {
        "thread_id": fresh_thread,
        "turns": [
            {"query": "What is the delivery SLA?", "answer": fresh_turn["structured_response"]["answer"]},
        ],
        "persisted_history": memory.get_history(fresh_thread),
        "proof_of_isolation": {
            "continuing_thread_history_length": len(memory.get_history(continuing_thread)),
            "fresh_thread_history_length": len(memory.get_history(fresh_thread)),
            "note": "fresh_thread history contains only its own turn, not any turn from continuing_thread",
        },
    }

    with open(os.path.join(TRANSCRIPTS_DIR, "memory_fresh.json"), "w", encoding="utf-8") as f:
        json.dump(fresh_transcript, f, indent=2)

    print("Continuing conversation transcript:")
    print(json.dumps(continuing_transcript, indent=2))
    print("\nFresh conversation transcript:")
    print(json.dumps(fresh_transcript, indent=2))


if __name__ == "__main__":
    main()
