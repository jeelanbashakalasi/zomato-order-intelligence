"""Deterministic support ticket classification."""

import json
import re

LABELS = (
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
)

# Fixed domain-based keyword rules.
RULES = {
    "payment_failure": (
        "payment", "deducted", "debited",
        "card declined", "charged", "upi"
    ),
    "refund": (
        "refund", "money back",
        "reimbursement", "reimburse"
    ),
    "account": (
        "account", "log in", "login", "otp",
        "phone number", "saved address"
    ),
    "wrong_item": (
        "missing", "wrong order", "wrong item",
        "different dish", "someone else"
    ),
    "food_quality": (
        "cold", "stale", "smelled", "tasted bad",
        "hair", "soggy", "undercooked",
        "oily", "poor quality", "spoiled"
    ),
    "delivery_delay": (
        "late", "rider", "waiting",
        "delivery time", "after an hour",
        "delayed", "delay"
    ),
}


def normalize_text(text):
    """Normalize case, punctuation and whitespace."""
    return " ".join(
        re.findall(r"[a-z0-9]+", text.lower())
    )


def render_prompt(text, prompt):
    """Insert the ticket without formatting JSON braces."""
    if prompt.count("{text}") != 1:
        raise ValueError("Expected exactly one text placeholder")

    return prompt.replace("{text}", text, 1)


def generate_stub_output(text):
    """Return deterministic JSON using fixed keyword rules."""
    normalized = " " + normalize_text(text) + " "

    for category, phrases in RULES.items():
        for phrase in phrases:
            if " " + phrase + " " in normalized:
                return json.dumps({"category": category})

    # Unknown tickets deliberately produce an invalid label.
    return json.dumps({"category": "unknown"})


def unique_json_keys(pairs):
    """Reject duplicate keys in JSON output."""
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value

    return result


def parse_category(raw_output):
    """Return a valid category or None for invalid output."""
    try:
        result = json.loads(
            raw_output,
            object_pairs_hook=unique_json_keys
        )
    except (ValueError, TypeError):
        return None

    if not isinstance(result, dict):
        return None

    if set(result) != {"category"}:
        return None

    category = result["category"]

    if not isinstance(category, str):
        return None

    if category not in LABELS:
        return None

    return category


def classify_ticket(text, prompt):
    """Classify a ticket using the permitted rule-based stub."""
    if not isinstance(text, str):
        return None

    # Validate and render the prompt interface.
    render_prompt(text, prompt)

    # Unlike an LLM, this stub uses only the ticket text.
    # Worked examples do not change its fixed rules.
    raw_output = generate_stub_output(text)

    return parse_category(raw_output)
