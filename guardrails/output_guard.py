"""Mask personal data and remove non-allowlisted links."""

import re
from urllib.parse import urlsplit

ALLOWED_DOMAINS = frozenset({
    "zomato.com",
    "www.zomato.com",
})

EMAIL_MASK = "[EMAIL_MASKED]"
PHONE_MASK = "[PHONE_MASKED]"
CARD_MASK = "[CARD_MASKED]"
LINK_MASK = "[LINK_REMOVED]"

EMAIL_PATTERN = (
    r"[a-z0-9.!#$%&'*+/=?^_`{|}~-]+"
    r"@[a-z0-9-]+(?:\.[a-z0-9-]+)+"
)

EXPLICIT_URL_PATTERN = (
    r"[a-z][a-z0-9+.-]*://[^\s<>'\"()\[\]{}]+"
)

BARE_URL_PATTERN = (
    r"(?<![\w@.])(?:[a-z0-9-]+\.)+[a-z]{2,63}"
    r"(?::[0-9]+)?"
    r"(?:[/?#][^\s<>'\"()\[\]{}]*)?"
    r"(?![\w@-]|\.[a-z0-9-])"
)

TOKEN_PATTERN = re.compile(
    f"(?P<url>{EXPLICIT_URL_PATTERN})"
    f"|(?P<email>{EMAIL_PATTERN})"
    f"|(?P<bare>{BARE_URL_PATTERN})",
    re.IGNORECASE,
)

EMAIL_RE = re.compile(
    EMAIL_PATTERN,
    re.IGNORECASE,
)

CARD_RE = re.compile(
    r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)"
)

PHONE_RE = re.compile(
    r"(?<!\d)(?:\d[ -]?){9}\d(?!\d)"
)


def allowed_url(url):
    """Compare parsed hostname exactly, not by substring."""
    try:
        parsed = urlsplit(
            url if "://" in url else "https://" + url
        )

        if parsed.scheme.lower() not in ("http", "https"):
            return False

        if parsed.username is not None:
            return False

        if parsed.password is not None:
            return False

        if parsed.port not in (None, 80, 443):
            return False

        return (
            parsed.hostname is not None
            and parsed.hostname.lower() in ALLOWED_DOMAINS
        )

    except ValueError:
        return False


def replace_token(match):
    value = match.group()

    if match.lastgroup == "email":
        return EMAIL_MASK

    url = value.rstrip(".,;:!?")
    suffix = value[len(url):]

    if allowed_url(url):
        return value

    return LINK_MASK + suffix


def filter_output(text):
    """Return sanitized response text."""
    if not isinstance(text, str):
        raise TypeError("Response must be text")

    text = TOKEN_PATTERN.sub(replace_token, text)

    text = EMAIL_RE.sub(EMAIL_MASK, text)

    # Cards first, so a 16-digit number is not
    # partially consumed by the mobile-number rule.
    text = CARD_RE.sub(CARD_MASK, text)
    text = PHONE_RE.sub(PHONE_MASK, text)

    return text
