"""Privacy, fail-closed data classification, and secret redaction primitives for Medibrief AI."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from medibrief.privacy.data_class import (
    APPROVED_LLM_PROVIDERS,
    CLOUD_PERMITTED_CLASSES,
    DATA_CLASS_STRICTNESS,
    DataClass,
    PrivacyViolationError,
    assert_provider_allowed,
    normalize_data_class,
    resolve_effective_data_class,
)
from medibrief.privacy.redaction import SecretRedactingFilter, redact_secrets

if TYPE_CHECKING:
    from medibrief.privacy.presidio_filter import (
        EXTENDED_MEDICAL_ALLOWLIST,
        MEDICAL_ALLOWLIST_50,
        MedicalPresidioScrubber,
        SafeDemographics,
        ScrubbedDocument,
        ScrubbedTextResult,
        extract_safe_demographics,
    )

_PRESIDIO_EXPORTS = frozenset(
    {
        "EXTENDED_MEDICAL_ALLOWLIST",
        "MEDICAL_ALLOWLIST_50",
        "MedicalPresidioScrubber",
        "SafeDemographics",
        "ScrubbedDocument",
        "ScrubbedTextResult",
        "extract_safe_demographics",
    }
)


def __getattr__(name: str) -> Any:
    """Lazy-load Presidio exports to avoid circular imports with ingest.schemas."""
    if name in _PRESIDIO_EXPORTS:
        from medibrief.privacy import presidio_filter

        return getattr(presidio_filter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "APPROVED_LLM_PROVIDERS",
    "CLOUD_PERMITTED_CLASSES",
    "DATA_CLASS_STRICTNESS",
    "DataClass",
    "EXTENDED_MEDICAL_ALLOWLIST",
    "MEDICAL_ALLOWLIST_50",
    "MedicalPresidioScrubber",
    "PrivacyViolationError",
    "SafeDemographics",
    "ScrubbedDocument",
    "ScrubbedTextResult",
    "SecretRedactingFilter",
    "assert_provider_allowed",
    "extract_safe_demographics",
    "normalize_data_class",
    "redact_secrets",
    "resolve_effective_data_class",
]
