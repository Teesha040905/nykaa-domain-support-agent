import pytest
from pydantic import ValidationError

from agent.schemas import StructuredResponse, validate_response, safe_validate_response


def test_valid_policy_response_validates():
    payload = {
        "answer": "Returns are accepted within 15 days.",
        "intent": "policy",
        "source_documents": ["return_policy"],
        "order": None,
        "grounded": True,
        "escalation_required": False,
    }
    resp = validate_response(payload)
    assert isinstance(resp, StructuredResponse)
    assert resp.intent == "policy"


def test_valid_order_status_response_validates():
    payload = {
        "answer": "Order ORD0001 is Delivered.",
        "intent": "order_status",
        "source_documents": [],
        "order": {
            "record_id": "ORD0001",
            "status": "Delivered",
            "order_value_inr": 1200,
            "escalation_score": 0.2,
            "escalation_required": False,
        },
        "grounded": True,
        "escalation_required": False,
    }
    resp = validate_response(payload)
    assert resp.order.record_id == "ORD0001"


def test_invalid_intent_raises():
    payload = {
        "answer": "x",
        "intent": "not_a_real_intent",
        "grounded": True,
    }
    with pytest.raises(ValidationError):
        validate_response(payload)


def test_missing_required_field_raises():
    payload = {"intent": "policy", "grounded": True}
    with pytest.raises(ValidationError):
        validate_response(payload)


def test_safe_validate_falls_back_on_invalid_payload():
    payload = {"intent": "bogus", "grounded": True}
    resp = safe_validate_response(payload)
    assert resp.intent == "fallback"
    assert resp.grounded is False
