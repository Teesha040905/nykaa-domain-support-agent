import json
import os
import tempfile

from agent.guardrails import mask_pii
from api.logging_utils import log_request, new_trace_id


def test_log_record_has_required_fields():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "requests.jsonl")
        record = log_request(
            trace_id=new_trace_id(),
            request_type="ask",
            latency_ms=12.3,
            status="ok",
            masked_query="What is the return policy?",
            metadata={"thread_id": "t1"},
            log_path=path,
        )
        assert "timestamp" in record
        assert "trace_id" in record
        assert record["request_type"] == "ask"
        assert record["latency_ms"] == 12.3
        assert record["status"] == "ok"


def test_raw_phone_number_never_appears_in_logs():
    raw_text = "Please call me back at 9876543210 about my order"
    masked = mask_pii(raw_text)["masked_text"]

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "requests.jsonl")
        log_request(
            trace_id=new_trace_id(),
            request_type="ask",
            latency_ms=5.0,
            status="ok",
            masked_query=masked,  # only the masked version is ever logged
            log_path=path,
        )
        raw_log_content = open(path, encoding="utf-8").read()
        assert "9876543210" not in raw_log_content
        assert "[PHONE_REDACTED]" in raw_log_content


def test_raw_card_number_never_appears_in_logs():
    raw_text = "my card ending 4321 was charged incorrectly"
    masked = mask_pii(raw_text)["masked_text"]

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "requests.jsonl")
        log_request(
            trace_id=new_trace_id(),
            request_type="ask",
            latency_ms=5.0,
            status="ok",
            masked_query=masked,
            log_path=path,
        )
        raw_log_content = open(path, encoding="utf-8").read()
        assert "4321" not in raw_log_content
        assert "[CARD_LAST4_REDACTED]" in raw_log_content


def test_log_lines_are_valid_json():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "requests.jsonl")
        for i in range(3):
            log_request(
                trace_id=new_trace_id(),
                request_type="ask",
                latency_ms=1.0,
                status="ok",
                masked_query=f"query {i}",
                log_path=path,
            )
        lines = open(path, encoding="utf-8").read().strip().splitlines()
        assert len(lines) == 3
        for line in lines:
            json.loads(line)  # must not raise
