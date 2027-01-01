"""Unit tests for NvidiaNimProvider: boundary privacy, OpenAI compatibility, discovery, errors."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from medibrief.llm.exceptions import (
    ProviderAuthError,
    ProviderConfigurationError,
    ProviderModelNotFoundError,
    ProviderRateLimitError,
    ProviderUnavailableError,
    StructuredOutputError,
)
from medibrief.llm.providers.nvidia_nim import NvidiaNimProvider
from medibrief.llm.types import (
    ChatMessage,
    LLMRequest,
    ModelRole,
    ProviderName,
    StructuredOutputMode,
)
from medibrief.privacy.data_class import DataClass, PrivacyViolationError


class SampleLabExtraction(BaseModel):
    test_name: str
    value: float
    unit: str


def _make_provider(
    handler: Any,
    *,
    api_key: str | None = "nvapi-UnitTestKey123456789",
    role_models: dict[ModelRole, str | None] | None = None,
    max_retries: int = 2,
    structured_output_mode: StructuredOutputMode = StructuredOutputMode.JSON_SCHEMA,
    verify_model_before_generate: bool = False,
) -> NvidiaNimProvider:
    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    return NvidiaNimProvider(
        api_key=api_key,
        base_url="https://integrate.api.nvidia.com/v1",
        role_models=role_models
        if role_models is not None
        else {
            ModelRole.EXTRACTION: "test-org/test-extraction-model",
            ModelRole.WRITER: "test-org/test-writer-model",
        },
        max_retries=max_retries,
        structured_output_mode=structured_output_mode,
        verify_model_before_generate=verify_model_before_generate,
        http_client=client,
        sleep_fn=lambda _seconds: None,
    )


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"data_class": DataClass.PRIVATE_REAL},
        {"data_class": DataClass.CREDENTIALED},
        {},  # fail-closed default is PRIVATE_REAL
        {"data_class": DataClass.SYNTHETIC, "context_data_classes": [DataClass.PRIVATE_REAL]},
        {"data_class": DataClass.PUBLIC, "context_data_classes": [DataClass.CREDENTIALED]},
        {"data_class": DataClass.SYNTHETIC, "contains_private_context": True},
    ],
)
def test_provider_boundary_blocks_private_and_credentialed_with_zero_http_calls(
    request_kwargs: dict[str, Any],
) -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={})

    provider = _make_provider(handler)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Patient John Doe ALT is 95 U/L")],
        **request_kwargs,
    )

    with pytest.raises(PrivacyViolationError):
        provider.generate(req)

    assert calls == 0


def test_missing_api_key_raises_configuration_error() -> None:
    provider = _make_provider(lambda _r: httpx.Response(200, json={}), api_key=None)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Synthetic test")],
        data_class=DataClass.SYNTHETIC,
    )
    with pytest.raises(ProviderConfigurationError):
        provider.generate(req)


def test_missing_role_model_raises_configuration_error_without_assuming_default() -> None:
    provider = _make_provider(
        lambda _r: httpx.Response(200, json={}),
        role_models={},
    )
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Synthetic test")],
        data_class=DataClass.SYNTHETIC,
        role=ModelRole.EXTRACTION,
    )
    with pytest.raises(ProviderConfigurationError) as exc_info:
        provider.generate(req)
    assert "discovery" in str(exc_info.value)


def test_chat_completions_success_and_structured_json_schema_format() -> None:
    captured_payload: dict[str, Any] = {}
    captured_auth: str | None = None

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal captured_payload, captured_auth
        assert req.method == "POST"
        assert str(req.url) == "https://integrate.api.nvidia.com/v1/chat/completions"
        captured_auth = req.headers.get("Authorization")
        captured_payload = json.loads(req.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "test-org/test-extraction-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"test_name": "ALT", "value": 82.0, "unit": "U/L"}',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 18, "total_tokens": 58},
            },
        )

    provider = _make_provider(handler)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Extract synthetic lab ALT 82 U/L")],
        data_class=DataClass.SYNTHETIC,
        role=ModelRole.EXTRACTION,
        response_schema=SampleLabExtraction,
    )

    resp = provider.generate(req)

    assert captured_auth == "Bearer nvapi-UnitTestKey123456789"
    assert "guided_json" not in captured_payload
    assert captured_payload["response_format"]["type"] == "json_schema"
    assert captured_payload["response_format"]["json_schema"]["strict"] is True
    assert resp.provider is ProviderName.NVIDIA_NIM
    assert resp.model == "test-org/test-extraction-model"
    assert resp.effective_data_class is DataClass.SYNTHETIC
    assert resp.parsed_json == {"test_name": "ALT", "value": 82.0, "unit": "U/L"}
    assert resp.usage is not None and resp.usage.total_tokens == 58


def test_invalid_structured_output_raises_structured_output_error() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": '{"test_name": "ALT"}'}}
                ]
            },
        )

    provider = _make_provider(handler)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Extract")],
        data_class=DataClass.PUBLIC,
        role=ModelRole.EXTRACTION,
        response_schema=SampleLabExtraction,
    )

    with pytest.raises(StructuredOutputError):
        provider.generate(req)


def test_live_model_discovery_and_verify_model_before_generate() -> None:
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(f"{req.method} {req.url.path}")
        if req.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "verified-org/live-model", "owned_by": "nvidia"},
                    ]
                },
            )
        return httpx.Response(500)

    provider = _make_provider(
        handler,
        role_models={ModelRole.WRITER: "deprecated-org/missing-model"},
        verify_model_before_generate=True,
    )

    assert provider.verify_model("verified-org/live-model") is True
    assert provider.verify_model("deprecated-org/missing-model") is False

    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Hello synthetic")],
        data_class=DataClass.SYNTHETIC,
        role=ModelRole.WRITER,
    )
    with pytest.raises(ProviderModelNotFoundError):
        provider.generate(req)

    # /chat/completions must never be invoked when pre-verification fails.
    assert all("/chat/completions" not in call for call in calls)


def test_auth_401_does_not_retry_and_redacts_secret() -> None:
    calls = 0
    secret = "nvapi-SecretEchoTest123456"

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, text=f"Invalid key {secret}")

    provider = _make_provider(handler, api_key=secret, max_retries=2)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Synthetic")],
        data_class=DataClass.SYNTHETIC,
    )
    with pytest.raises(ProviderAuthError) as exc_info:
        provider.generate(req)

    assert calls == 1
    assert secret not in str(exc_info.value)
    assert secret not in repr(provider)


def test_404_raises_model_not_found_without_retry() -> None:
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, text="model not found")

    provider = _make_provider(handler, max_retries=2)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Synthetic")],
        data_class=DataClass.SYNTHETIC,
    )
    with pytest.raises(ProviderModelNotFoundError):
        provider.generate(req)
    assert calls == 1


def test_429_respects_short_retry_after_and_recovers() -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1"}, text="rate limited")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Recovered"}}]},
        )

    provider = _make_provider(handler, max_retries=2)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Synthetic")],
        data_class=DataClass.SYNTHETIC,
    )
    resp = provider.generate(req)
    assert attempts == 2
    assert resp.content == "Recovered"


def test_429_with_long_cooldown_fails_fast_without_hammering() -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, headers={"Retry-After": "60"}, text="cooldown active")

    provider = _make_provider(handler, max_retries=2)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Synthetic")],
        data_class=DataClass.SYNTHETIC,
    )
    with pytest.raises(ProviderRateLimitError) as exc_info:
        provider.generate(req)

    assert attempts == 1
    assert exc_info.value.retry_after_seconds == 60.0


def test_503_retries_bounded_then_raises_unavailable() -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="service unavailable")

    provider = _make_provider(handler, max_retries=2)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Synthetic")],
        data_class=DataClass.SYNTHETIC,
    )
    with pytest.raises(ProviderUnavailableError):
        provider.generate(req)

    assert attempts == 3  # initial attempt + 2 retries


def test_reasoning_model_exhausting_max_tokens_raises_clear_structured_error() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3-ultra-550b-a55b",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "Thinking step by step...",
                        },
                        "finish_reason": "length",
                    }
                ],
            },
        )

    provider = _make_provider(handler)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Synthetic")],
        data_class=DataClass.SYNTHETIC,
        max_tokens=128,
    )
    with pytest.raises(StructuredOutputError) as exc_info:
        provider.generate(req)
    assert "reasoning_content" in str(exc_info.value)


def test_reasoning_model_captures_reasoning_content_and_parses_json() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3-ultra-550b-a55b",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"test_name": "ALT", "value": 42.0, "unit": "U/L"}',
                            "reasoning_content": "Identified ALT value 42 U/L.",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    provider = _make_provider(handler)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Synthetic ALT 42 U/L")],
        data_class=DataClass.SYNTHETIC,
        role=ModelRole.EXTRACTION,
        response_schema=SampleLabExtraction,
    )
    resp = provider.generate(req)
    assert resp.parsed_json == {"test_name": "ALT", "value": 42.0, "unit": "U/L"}
    assert resp.reasoning_content == "Identified ALT value 42 U/L."
