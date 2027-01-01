"""Tests for fail-closed DataClass normalization, taint propagation, and NVIDIA NIM policy."""

from __future__ import annotations

import pytest

from medibrief.llm.types import ChatMessage, LLMRequest, ProviderName
from medibrief.privacy.data_class import (
    DataClass,
    PrivacyViolationError,
    assert_provider_allowed,
    normalize_data_class,
    resolve_effective_data_class,
)


def test_llm_request_defaults_fail_closed_to_private_real() -> None:
    req = LLMRequest(messages=[ChatMessage(role="user", content="Explain my lab report.")])
    assert req.data_class is DataClass.PRIVATE_REAL
    assert req.effective_data_class() is DataClass.PRIVATE_REAL


@pytest.mark.parametrize("raw_value", [None, "", "   ", "unknown_class", "internal", 123])
def test_normalize_data_class_fails_closed_for_missing_or_unknown(raw_value: object) -> None:
    assert normalize_data_class(raw_value) is DataClass.PRIVATE_REAL  # type: ignore[arg-type]


def test_taint_propagation_selects_strictest_class() -> None:
    assert (
        resolve_effective_data_class(DataClass.SYNTHETIC, [DataClass.PUBLIC])
        is DataClass.PUBLIC
    )
    assert (
        resolve_effective_data_class(DataClass.SYNTHETIC, [DataClass.CREDENTIALED])
        is DataClass.CREDENTIALED
    )
    assert (
        resolve_effective_data_class(
            DataClass.SYNTHETIC,
            [DataClass.PUBLIC, DataClass.CREDENTIALED, DataClass.PRIVATE_REAL],
        )
        is DataClass.PRIVATE_REAL
    )
    assert (
        resolve_effective_data_class(
            DataClass.PUBLIC,
            [DataClass.SYNTHETIC],
            contains_private_context=True,
        )
        is DataClass.PRIVATE_REAL
    )


@pytest.mark.parametrize("data_class", [DataClass.SYNTHETIC, DataClass.PUBLIC])
def test_nvidia_nim_allowed_for_synthetic_and_public(data_class: DataClass) -> None:
    resolved = assert_provider_allowed(ProviderName.NVIDIA_NIM, data_class)
    assert resolved is data_class


@pytest.mark.parametrize(
    "data_class",
    [DataClass.PRIVATE_REAL, DataClass.CREDENTIALED, None, "unrecognized"],
)
def test_nvidia_nim_blocked_for_private_credentialed_or_unknown(
    data_class: DataClass | str | None,
) -> None:
    with pytest.raises(PrivacyViolationError) as exc_info:
        assert_provider_allowed(ProviderName.NVIDIA_NIM, data_class)
    assert isinstance(exc_info.value, PermissionError)
    assert exc_info.value.provider == "nvidia_nim"


def test_nvidia_nim_blocked_when_tainted_by_private_report_or_conversation() -> None:
    with pytest.raises(PrivacyViolationError):
        assert_provider_allowed(
            ProviderName.NVIDIA_NIM,
            DataClass.SYNTHETIC,
            context_classes=[DataClass.PRIVATE_REAL],
        )

    with pytest.raises(PrivacyViolationError):
        assert_provider_allowed(
            ProviderName.NVIDIA_NIM,
            DataClass.PUBLIC,
            context_classes=[DataClass.CREDENTIALED],
        )

    with pytest.raises(PrivacyViolationError):
        assert_provider_allowed(
            ProviderName.NVIDIA_NIM,
            DataClass.SYNTHETIC,
            contains_private_context=True,
        )


@pytest.mark.parametrize("provider_name", ["unknown_vendor", "openai", "gemini", "local_llm"])
def test_unapproved_providers_are_always_rejected(provider_name: str) -> None:
    with pytest.raises(PrivacyViolationError):
        assert_provider_allowed(provider_name, DataClass.SYNTHETIC)
