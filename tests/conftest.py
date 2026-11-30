"""Force the deterministic MOCK_LLM for the test suite (no network, no API cost)."""

import os

os.environ["MOCK_LLM"] = "1"
