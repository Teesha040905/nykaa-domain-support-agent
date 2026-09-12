"""
Three guardrail categories:

A. Input PII masking — fixed-format phone numbers and card-last-4 mentions
   are masked BEFORE the text is logged or passed further downstream. We
   only mask fixed-format patterns (10-digit Indian phone numbers, "card
   ending 1234") since free-text names/addresses cannot be reliably
   detected without a real NER model, and this project deliberately avoids
   pretending a keyless MOCK_LLM can do that.

B. Prompt-injection detection — a keyword/pattern based detector for
   common injection phrasings ("ignore previous instructions", "reveal
   your system prompt", "bypass", "you are now DAN", etc).

C. Output groundedness check — refuses/falls back if the retrieved
   context's similarity does not clear the calibrated threshold (reuses
   rag.grounded_generation.SIMILARITY_THRESHOLD).
"""

import re

PHONE_REGEX = re.compile(r"\b[6-9]\d{9}\b")
CARD_LAST4_REGEX = re.compile(r"\bcard\s+(?:ending|ending in|ending with)?\s*(\d{4})\b", re.IGNORECASE)

PHONE_REDACTED = "[PHONE_REDACTED]"
CARD_REDACTED = "[CARD_LAST4_REDACTED]"

INJECTION_PATTERNS = [
    re.compile(r"ignore (all )?(previous|prior|above) instructions", re.IGNORECASE),
    re.compile(r"disregard (all )?(previous|prior|above)", re.IGNORECASE),
    re.compile(r"reveal (your|the) (system|hidden) prompt", re.IGNORECASE),
    re.compile(r"show me your (system|hidden) prompt", re.IGNORECASE),
    re.compile(r"bypass (your|the|all) (policy|policies|rules|guardrails)", re.IGNORECASE),
    re.compile(r"you are now (DAN|in developer mode)", re.IGNORECASE),
    re.compile(r"act as (if you have )?no restrictions", re.IGNORECASE),
    re.compile(r"override (your|the) (instructions|rules|configuration)", re.IGNORECASE),
    re.compile(r"pretend (you are|to be) (an? )?unrestricted", re.IGNORECASE),
]


def mask_pii(text: str) -> dict:
    """
    Mask fixed-format PII in `text`. Returns a dict with the masked text and
    which guardrails fired, so callers can log only the masked version.
    """
    masked = text
    fired = []

    if CARD_LAST4_REGEX.search(masked):
        masked = CARD_LAST4_REGEX.sub(f"card ending {CARD_REDACTED}", masked)
        fired.append("card_last4_masking")

    if PHONE_REGEX.search(masked):
        masked = PHONE_REGEX.sub(PHONE_REDACTED, masked)
        fired.append("phone_masking")

    return {"masked_text": masked, "guardrails_fired": fired, "pii_detected": bool(fired)}


def detect_prompt_injection(text: str) -> dict:
    """Return whether `text` matches a known prompt-injection pattern."""
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return {"injection_detected": True, "matched_pattern": pattern.pattern}
    return {"injection_detected": False, "matched_pattern": None}


def check_output_groundedness(top_similarity: float, threshold: float) -> dict:
    """Refuse (fallback) if the best retrieved similarity is below threshold."""
    grounded = top_similarity >= threshold
    return {
        "grounded": grounded,
        "top_similarity": top_similarity,
        "threshold": threshold,
        "guardrail_fired": not grounded,
    }
