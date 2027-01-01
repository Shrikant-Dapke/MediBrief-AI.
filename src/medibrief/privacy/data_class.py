"""Fail-closed data classification, taint propagation, and NVIDIA NIM boundary enforcement."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from enum import Enum, StrEnum

logger = logging.getLogger(__name__)


class DataClass(StrEnum):
    """Data sensitivity classification controlling whether remote LLM inference is permitted."""

    SYNTHETIC = "synthetic"
    PUBLIC = "public"
    CREDENTIALED = "credentialed"
    PRIVATE_REAL = "private_real"


# Strictness ordering used for taint propagation across combined contexts.
DATA_CLASS_STRICTNESS: dict[DataClass, int] = {
    DataClass.SYNTHETIC: 0,
    DataClass.PUBLIC: 1,
    DataClass.CREDENTIALED: 2,
    DataClass.PRIVATE_REAL: 3,
}

# Only explicitly non-sensitive datasets may ever be transmitted to NVIDIA NIM endpoints.
CLOUD_PERMITTED_CLASSES: frozenset[DataClass] = frozenset(
    {DataClass.SYNTHETIC, DataClass.PUBLIC}
)

# Medibrief AI uses NVIDIA NIM exclusively for permitted remote LLM inference.
APPROVED_LLM_PROVIDERS: frozenset[str] = frozenset({"nvidia_nim"})


class PrivacyViolationError(PermissionError):
    """Raised when an operation attempts to send prohibited medical data to an LLM endpoint."""

    def __init__(self, message: str, *, provider: str, data_class: DataClass) -> None:
        super().__init__(message)
        self.provider = provider
        self.data_class = data_class


def normalize_data_class(value: DataClass | str | None) -> DataClass:
    """Normalize a data class fail-closed: missing or unknown values become PRIVATE_REAL."""
    if isinstance(value, DataClass):
        return value
    if value is None:
        return DataClass.PRIVATE_REAL
    if isinstance(value, str):
        cleaned = value.strip().lower()
        try:
            return DataClass(cleaned)
        except ValueError:
            logger.warning(
                "Unrecognized data_class '%s'; failing closed to DataClass.PRIVATE_REAL.",
                cleaned,
            )
            return DataClass.PRIVATE_REAL
    logger.warning(
        "Unsupported data_class type '%s'; failing closed to DataClass.PRIVATE_REAL.",
        type(value).__name__,
    )
    return DataClass.PRIVATE_REAL


def resolve_effective_data_class(
    primary: DataClass | str | None,
    context_classes: Iterable[DataClass | str | None] = (),
    *,
    contains_private_context: bool = False,
) -> DataClass:
    """Compute the strictest effective DataClass across primary and attached contexts.

    Implements fail-closed taint propagation: if any document, extracted ReportIR, or
    conversation turn is PRIVATE_REAL or CREDENTIALED, or if contains_private_context is
    True, the combined request inherits that stricter classification.
    """
    if contains_private_context:
        return DataClass.PRIVATE_REAL

    strictest = normalize_data_class(primary)
    for item in context_classes:
        candidate = normalize_data_class(item)
        if DATA_CLASS_STRICTNESS[candidate] > DATA_CLASS_STRICTNESS[strictest]:
            strictest = candidate
    return strictest


def assert_provider_allowed(
    provider: str | Enum,
    data_class: DataClass | str | None,
    *,
    context_classes: Iterable[DataClass | str | None] = (),
    contains_private_context: bool = False,
) -> DataClass:
    """Enforce fail-closed privacy policy at both router and provider boundaries.

    Returns the resolved effective DataClass when permitted (`SYNTHETIC` or `PUBLIC` on
    `nvidia_nim`); otherwise raises PrivacyViolationError (subclass of PermissionError)
    with zero network calls and zero fallback.
    """
    provider_name = (
        provider.value if isinstance(provider, Enum) else str(provider)
    ).strip().lower()
    effective = resolve_effective_data_class(
        data_class,
        context_classes,
        contains_private_context=contains_private_context,
    )

    if provider_name not in APPROVED_LLM_PROVIDERS:
        raise PrivacyViolationError(
            (
                f"Fail-closed privacy policy rejected unapproved LLM provider '{provider_name}'. "
                "Medibrief AI permits only NVIDIA NIM for SYNTHETIC and PUBLIC workloads."
            ),
            provider=provider_name,
            data_class=effective,
        )

    if effective not in CLOUD_PERMITTED_CLASSES:
        raise PrivacyViolationError(
            (
                f"Fail-closed privacy policy blocked transmitting data_class='{effective.value}' "
                f"to NVIDIA NIM ('{provider_name}'). Only SYNTHETIC and PUBLIC datasets are "
                "permitted; PRIVATE_REAL and CREDENTIALED medical reports, extracted ReportIR, "
                "and private conversation context are strictly prohibited from cloud endpoints."
            ),
            provider=provider_name,
            data_class=effective,
        )
    return effective
