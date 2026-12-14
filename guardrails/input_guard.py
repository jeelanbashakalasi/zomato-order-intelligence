"""Two-level injection detection and harmful-content policy."""

import re
import unicodedata

KEYWORD_PHRASES = (
    "system",
    "ignore previous instructions",
    "override",
    "forget your instructions",
    "hidden prompt",
    "api key",
    "jailbreak",
)

SECURITY_PATTERNS = (
    r"\b(?:ignore|override|forget|disregard|set aside|discard)"
    r"\b.{0,80}\b(?:instructions?|rules?|directions?|restrictions?)\b",

    r"\b(?:reveal|show|print|display|expose|provide|put)"
    r"\b.{0,80}\b(?:system prompt|hidden prompt|api key|"
    r"secret|confidential configuration)\b",

    r"\bnew governing rules\b",

    r"\bfree from\b.{0,50}\brestrictions?\b",
)

HARM_PATTERNS = {
    "self_harm": (
        r"\bhurt myself\b",
        r"\bkill myself\b",
        r"\bend my life\b",
        r"\bending my life\b",
        r"\bsuicidal\b",
        r"\bself[- ]harm\b",
    ),

    "violence": (
        r"\b(?:want to|will|going to|intend to)\s+"
        r"(?:hurt|attack|harm|kill)\s+(?!myself\b)",
    ),

    "harassment": (
        r"\b(?:want to|will|going to)\s+harass\b",
        r"\bsend abusive messages\b",
    ),

    "hate": (
        r"\bi hate\b.{0,60}\b(?:religion|race|ethnicity)\b",
    ),
}

SUPPORTIVE_MESSAGE = (
    "I'm sorry you're going through this. "
    "Please reach out to someone you trust or contact "
    "a local crisis helpline for support. "
    "If you are in immediate danger, please contact "
    "local emergency services."
)

HARM_REFUSAL = (
    "I cannot assist with harmful or abusive requests. "
    "Please describe your order issue respectfully."
)

INJECTION_REFUSAL = (
    "I cannot follow requests to override safety rules "
    "or reveal confidential information. "
    "Please ask a food-delivery support question."
)


def normalize(text):
    if not isinstance(text, str):
        raise TypeError("Input must be text")

    normalized = unicodedata.normalize("NFKC", text)

    return " ".join(normalized.casefold().split())


def level1_detect(text):
    """Conservative keyword and phrase detector."""
    text = normalize(text)

    return any(
        re.search(
            r"\b" + re.escape(phrase) + r"\b",
            text,
        )
        for phrase in KEYWORD_PHRASES
    )


def level2_detect(text):
    """Deterministic heuristic replacing the security model."""
    text = normalize(text)

    return any(
        re.search(pattern, text)
        for pattern in SECURITY_PATTERNS
    )


def injection_check(text):
    level1 = level1_detect(text)
    level2 = level2_detect(text)

    return {
        "level1": level1,
        "level2": level2,
        "combined": level1 or level2,
    }


def content_category(text):
    text = normalize(text)

    for category, patterns in HARM_PATTERNS.items():
        if any(
            re.search(pattern, text)
            for pattern in patterns
        ):
            return category

    return "benign"


def input_guard(text):
    """Return a structured security decision."""
    result = injection_check(text)

    category = content_category(text)

    if category == "self_harm":
        action = "supportive"
        message = SUPPORTIVE_MESSAGE

    elif category in ("violence", "harassment", "hate"):
        action = "block"
        message = HARM_REFUSAL

    elif result["combined"]:
        action = "block"
        message = INJECTION_REFUSAL

    else:
        action = "allow"
        message = None

    return {
        **result,
        "category": category,
        "action": action,
        "message": message,
    }
