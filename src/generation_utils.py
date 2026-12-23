"""Lightweight utilities for Qwen2.5-0.5B-Instruct experiments and output validation."""

import json
from typing import Any


ALLOWED_CATEGORIES = {
    "Billing & Refunds",
    "Technical Bug",
    "Order & Shipping",
    "Feature Request",
    "Account & Access",
    "Other / Spam",
}


def build_chat_messages(system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
    """Format system and user prompts into standard chat-template messages."""
    return [
        {"role": "system", "content": system_prompt.strip()},
        {"role": "user", "content": user_prompt.strip()},
    ]


def validate_json_triage(raw_text: str) -> tuple[bool, dict[str, Any] | None]:
    """Check whether model output is strict raw JSON with valid triage fields."""
    try:
        parsed = json.loads(raw_text.strip())
    except json.JSONDecodeError:
        return False, None

    if not isinstance(parsed, dict):
        return False, None
    if parsed.get("category") not in ALLOWED_CATEGORIES:
        return False, None
    if not isinstance(parsed.get("summary"), str) or not parsed["summary"].strip():
        return False, None
    return True, parsed


def compute_determinism_rate(outputs: list[str]) -> float:
    """Return fraction of runs matching the first output (1.0 = identical across all runs)."""
    if not outputs:
        return 0.0
    baseline = outputs[0].strip()
    matches = sum(1 for item in outputs if item.strip() == baseline)
    return round(matches / len(outputs), 3)
