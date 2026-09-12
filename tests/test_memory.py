import os
import tempfile

from agent.memory import ConversationMemory


def test_append_and_get_history():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "mem.json")
        mem = ConversationMemory(path)
        mem.append_turn("thread-a", "user", "What is the return policy?")
        mem.append_turn("thread-a", "assistant", "Returns within 15 days.")
        history = mem.get_history("thread-a")
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"


def test_threads_are_isolated():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "mem.json")
        mem = ConversationMemory(path)
        mem.append_turn("thread-a", "user", "hello a")
        mem.append_turn("thread-b", "user", "hello b")
        assert len(mem.get_history("thread-a")) == 1
        assert len(mem.get_history("thread-b")) == 1
        assert mem.get_history("thread-a")[0]["content"] == "hello a"


def test_reset_thread_clears_history():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "mem.json")
        mem = ConversationMemory(path)
        mem.append_turn("thread-a", "user", "hello")
        assert mem.thread_exists("thread-a")
        mem.reset_thread("thread-a")
        assert not mem.thread_exists("thread-a")
        assert mem.get_history("thread-a") == []


def test_fresh_thread_has_no_prior_state():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "mem.json")
        mem = ConversationMemory(path)
        mem.append_turn("thread-a", "user", "existing history")
        # a brand-new thread id must not see thread-a's history
        assert mem.get_history("thread-fresh") == []


def test_persistence_across_instances():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "mem.json")
        mem1 = ConversationMemory(path)
        mem1.append_turn("thread-a", "user", "persisted message")
        mem2 = ConversationMemory(path)
        assert mem2.get_history("thread-a")[0]["content"] == "persisted message"
