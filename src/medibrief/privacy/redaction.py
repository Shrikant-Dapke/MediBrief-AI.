"""Credential and API-key redaction helpers for logs, exceptions, and diagnostics."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable

REDACTED_TOKEN = "[REDACTED_SECRET]"  # noqa: S105

# Common provider credential formats that must never appear in logs or tracebacks.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"nvapi-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)([^\s'\",;]+)"),
    re.compile(r"(?i)(\bbearer\s+)([A-Za-z0-9._\-]{10,})"),
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_\-]{10,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{10,}\b"),
)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub known API key patterns, Bearer tokens, and explicit secret values from text."""
    if not text:
        return text

    sanitized = text
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            sanitized = sanitized.replace(secret, REDACTED_TOKEN)

    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            sanitized = pattern.sub(rf"\1{REDACTED_TOKEN}", sanitized)
        else:
            sanitized = pattern.sub(REDACTED_TOKEN, sanitized)
    return sanitized


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips API keys and Bearer credentials from every LogRecord."""

    def __init__(self, extra_secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._extra_secrets: tuple[str, ...] = tuple(
            s for s in extra_secrets if s and len(s) >= 4
        )

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_secrets(rendered, self._extra_secrets)
        record.args = None

        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text, self._extra_secrets)
        return True
