"""Tests ensuring API credentials never leak into logs, repr output, or exceptions."""

from __future__ import annotations

import logging

import pytest
from pydantic import SecretStr

from medibrief.config import MedibriefSettings
from medibrief.llm.exceptions import ProviderAuthError
from medibrief.privacy.redaction import REDACTED_TOKEN, SecretRedactingFilter, redact_secrets


def test_redact_secrets_scrubs_nvapi_and_bearer_tokens() -> None:
    fake_nv_key = "nvapi-TestKey1234567890abcdef"
    raw = (
        f"Request failed with Authorization: Bearer {fake_nv_key} "
        f"and custom token my-super-secret-value."
    )
    scrubbed = redact_secrets(raw, extra_secrets=("my-super-secret-value",))

    assert fake_nv_key not in scrubbed
    assert "my-super-secret-value" not in scrubbed
    assert REDACTED_TOKEN in scrubbed


def test_logging_filter_scrubs_msg_and_args(caplog: pytest.LogCaptureFixture) -> None:
    fake_nv_key = "nvapi-LogLeakTest9876543210"
    logger = logging.getLogger("medibrief.test.redaction")
    logger.setLevel(logging.INFO)
    redactor = SecretRedactingFilter(extra_secrets=(fake_nv_key,))
    logger.addFilter(redactor)
    try:
        with caplog.at_level(logging.INFO, logger="medibrief.test.redaction"):
            logger.error("Failed header Authorization: Bearer %s", fake_nv_key)
    finally:
        logger.removeFilter(redactor)

    assert caplog.records
    rendered = caplog.records[0].getMessage()
    assert fake_nv_key not in rendered
    assert REDACTED_TOKEN in rendered


def test_settings_repr_excludes_api_keys() -> None:
    fake_key = "nvapi-SettingsSecret12345678"
    settings = MedibriefSettings(
        _env_file=None,  # type: ignore[call-arg]
        nvidia_api_key=SecretStr(fake_key),
        hf_token=SecretStr("hf_FakeToken1234567890"),
    )
    representation = repr(settings)
    assert fake_key not in representation
    assert "hf_FakeToken1234567890" not in representation
    assert settings.has_nvidia_api_key() is True


def test_provider_exception_scrubs_secret_automatically() -> None:
    fake_key = "nvapi-ErrorEcho999888777"
    err = ProviderAuthError(
        f"Upstream echoed {fake_key} in 401 response",
        provider="nvidia_nim",
        status_code=401,
        extra_secrets=(fake_key,),
    )
    assert fake_key not in str(err)
    assert REDACTED_TOKEN in str(err)
