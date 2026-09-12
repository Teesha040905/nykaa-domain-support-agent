"""
Structured output schema for every agent response. Every final response is
validated through StructuredResponse before being returned from the graph,
the FastAPI layer, or the demo scripts.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError


class OrderInfo(BaseModel):
    record_id: str
    status: str
    order_value_inr: int
    escalation_score: float
    escalation_required: bool


class StructuredResponse(BaseModel):
    answer: str
    intent: Literal["policy", "order_status", "fallback"]
    source_documents: list[str] = Field(default_factory=list)
    order: Optional[OrderInfo] = None
    grounded: bool
    escalation_required: bool = False
    trace_id: Optional[str] = None


def validate_response(payload: dict) -> StructuredResponse:
    """Validate a raw dict against StructuredResponse, raising on failure."""
    return StructuredResponse.model_validate(payload)


def safe_validate_response(payload: dict) -> StructuredResponse:
    """
    Validate a raw dict, falling back to a safe generic error response if
    validation fails, instead of ever returning an unvalidated payload.
    """
    try:
        return validate_response(payload)
    except ValidationError:
        return StructuredResponse(
            answer="I don't know based on the available knowledge base.",
            intent="fallback",
            source_documents=[],
            order=None,
            grounded=False,
            escalation_required=False,
        )
