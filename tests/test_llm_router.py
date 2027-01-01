"""Tests for NVIDIA-NIM-only LLMRouter: privacy gates, role routing, cache, and errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from medibrief.config import MedibriefSettings
from medibrief.llm.cache import PromptCache
from medibrief.llm.exceptions import (
    ProviderAuthError,
    ProviderConfigurationError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from medibrief.llm.providers.nvidia_nim import NvidiaNimProvider
from medibrief.llm.router import LLMRouter
from medibrief.llm.types import ChatMessage, LLMRequest, ModelRole, ProviderName
from medibrief.privacy.data_class import DataClass, PrivacyViolationError


def _ok_nim_handler(req: httpx.Request) -> httpx.Response:
    body = json.loads(req.content.decode("utf-8"))
    return httpx.Response(
        200,
        json={
            "model": f"canonical/{body['model']}",
            "choices": [{"message": {"role": "assistant", "content": f"reply:{body['model']}"}}],
        },
    )


def _build_router(
    tmp_path: Path,
    *,
    nim_handler: Any = _ok_nim_handler,
    enable_nvidia_nim: bool = True,
    nvidia_api_key: str | None = "nvapi-RouterTestKey123456",
) -> tuple[LLMRouter, dict[str, int]]:
    counts = {"nim_http": 0}

    def counting_nim(req: httpx.Request) -> httpx.Response:
        counts["nim_http"] += 1
        return nim_handler(req)

    settings = MedibriefSettings(
        _env_file=None,  # type: ignore[call-arg]
        enable_nvidia_nim=enable_nvidia_nim,
        nvidia_api_key=SecretStr(nvidia_api_key) if nvidia_api_key else None,
        nvidia_classification_model="verified/nim-classifier",
        nvidia_extraction_model="verified/nim-extraction",
        nvidia_writer_model="verified/nim-writer",
        nvidia_planning_model="verified/nim-planner",
        nvidia_judge_model="verified/nim-judge",
        cache_path=tmp_path / "cache",
    )

    nim = NvidiaNimProvider(
        api_key=settings.nvidia_api_key,
        role_models={
            ModelRole.CLASSIFICATION: settings.nvidia_model_for_role("classification"),
            ModelRole.EXTRACTION: settings.nvidia_model_for_role("extraction"),
            ModelRole.WRITER: settings.nvidia_model_for_role("writer"),
            ModelRole.PLANNING: settings.nvidia_model_for_role("planning"),
            ModelRole.JUDGE: settings.nvidia_model_for_role("judge"),
        },
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(counting_nim)),
        sleep_fn=lambda _s: None,
    )
    cache = PromptCache(tmp_path / "cache")
    router = LLMRouter(settings=settings, nvidia_provider=nim, cache=cache)
    return router, counts


@pytest.mark.parametrize("data_class", [DataClass.SYNTHETIC, DataClass.PUBLIC])
def test_synthetic_and_public_route_to_nvidia_nim(tmp_path: Path, data_class: DataClass) -> None:
    router, counts = _build_router(tmp_path)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Explain synthetic lab report.")],
        data_class=data_class,
        role=ModelRole.WRITER,
    )

    resp = router.generate(req)
    assert resp.provider is ProviderName.NVIDIA_NIM
    assert resp.content == "reply:verified/nim-writer"
    assert resp.effective_data_class is data_class
    assert counts["nim_http"] == 1
    router.close()


@pytest.mark.parametrize(
    "role,expected_model",
    [
        (ModelRole.CLASSIFICATION, "verified/nim-classifier"),
        (ModelRole.EXTRACTION, "verified/nim-extraction"),
        (ModelRole.WRITER, "verified/nim-writer"),
        (ModelRole.PLANNING, "verified/nim-planner"),
        (ModelRole.JUDGE, "verified/nim-judge"),
    ],
)
def test_configurable_model_assignment_per_role(
    tmp_path: Path, role: ModelRole, expected_model: str
) -> None:
    router, counts = _build_router(tmp_path)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content=f"Synthetic task for {role.value}")],
        data_class=DataClass.SYNTHETIC,
        role=role,
    )

    resp = router.generate(req)
    assert resp.content == f"reply:{expected_model}"
    assert counts["nim_http"] == 1
    router.close()


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {},  # fail-closed default PRIVATE_REAL
        {"data_class": DataClass.PRIVATE_REAL},
        {"data_class": DataClass.CREDENTIALED},
        {"data_class": DataClass.SYNTHETIC, "context_data_classes": [DataClass.PRIVATE_REAL]},
        {"data_class": DataClass.PUBLIC, "context_data_classes": [DataClass.CREDENTIALED]},
        {"data_class": DataClass.SYNTHETIC, "contains_private_context": True},
    ],
)
def test_router_hard_blocks_prohibited_data_with_zero_network_calls(
    tmp_path: Path, request_kwargs: dict[str, Any]
) -> None:
    router, counts = _build_router(tmp_path)
    req = LLMRequest(
        messages=[ChatMessage(role="user", content="Private patient ALT 110 U/L")],
        **request_kwargs,
    )

    with pytest.raises(PrivacyViolationError):
        router.generate(req)

    # Zero outbound HTTP requests, zero fallback, zero silent downgrade.
    assert counts["nim_http"] == 0
    router.close()


def test_prohibited_request_never_reads_or_writes_cache(tmp_path: Path) -> None:
    router, counts = _build_router(tmp_path)
    # Seed cache with identical prompt under SYNTHETIC first.
    syn_req = LLMRequest(
        messages=[ChatMessage(role="user", content="Identical message")],
        data_class=DataClass.SYNTHETIC,
    )
    first = router.generate(syn_req)
    assert first.from_cache is False
    assert counts["nim_http"] == 1

    # Same text marked PRIVATE_REAL must still raise PrivacyViolationError (never serve cache!).
    priv_req = LLMRequest(
        messages=[ChatMessage(role="user", content="Identical message")],
        data_class=DataClass.PRIVATE_REAL,
    )
    with pytest.raises(PrivacyViolationError):
        router.generate(priv_req)

    assert counts["nim_http"] == 1
    router.close()


def test_cache_hits_for_synthetic_even_when_server_returns_canonical_model_alias(
    tmp_path: Path,
) -> None:
    router, counts = _build_router(tmp_path)
    syn_req = LLMRequest(
        messages=[ChatMessage(role="user", content="Same synthetic prompt")],
        data_class=DataClass.SYNTHETIC,
    )
    first = router.generate(syn_req)
    second = router.generate(syn_req)
    assert first.from_cache is False
    assert second.from_cache is True
    assert counts["nim_http"] == 1
    router.close()


def test_provider_errors_propagate_without_fallback(tmp_path: Path) -> None:
    router_429, _ = _build_router(
        tmp_path / "r429",
        nim_handler=lambda _r: httpx.Response(429, headers={"Retry-After": "60"}, text="limit"),
    )
    with pytest.raises(ProviderRateLimitError):
        router_429.generate(
            LLMRequest(
                messages=[ChatMessage(role="user", content="x")],
                data_class=DataClass.SYNTHETIC,
            )
        )
    router_429.close()

    router_401, _ = _build_router(
        tmp_path / "r401",
        nim_handler=lambda _r: httpx.Response(401, text="bad key"),
    )
    with pytest.raises(ProviderAuthError):
        router_401.generate(
            LLMRequest(
                messages=[ChatMessage(role="user", content="x")],
                data_class=DataClass.PUBLIC,
            )
        )
    router_401.close()

    router_503, _ = _build_router(
        tmp_path / "r503",
        nim_handler=lambda _r: httpx.Response(503, text="down"),
    )
    with pytest.raises(ProviderUnavailableError):
        router_503.generate(
            LLMRequest(
                messages=[ChatMessage(role="user", content="x")],
                data_class=DataClass.SYNTHETIC,
            )
        )
    router_503.close()


def test_enable_nvidia_nim_false_kill_switch_raises_configuration_error(tmp_path: Path) -> None:
    router, counts = _build_router(tmp_path, enable_nvidia_nim=False)
    with pytest.raises(ProviderConfigurationError):
        router.generate(
            LLMRequest(
                messages=[ChatMessage(role="user", content="x")],
                data_class=DataClass.SYNTHETIC,
            )
        )
    assert counts["nim_http"] == 0
    router.close()


def test_unassigned_judge_model_stays_unassigned_without_writer_fallback() -> None:
    settings = MedibriefSettings(
        _env_file=None,  # type: ignore[call-arg]
        nvidia_api_key=SecretStr("nvapi-JudgeUnassignedTest123"),
        nvidia_writer_model="nvidia/nemotron-3-ultra-550b-a55b",
        nvidia_judge_model=None,
    )
    assert settings.nvidia_model_for_role("writer") == "nvidia/nemotron-3-ultra-550b-a55b"
    assert settings.nvidia_model_for_role("judge") is None

    provider = NvidiaNimProvider(
        api_key=settings.nvidia_api_key,
        role_models={
            ModelRole.WRITER: settings.nvidia_model_for_role("writer"),
            ModelRole.JUDGE: settings.nvidia_model_for_role("judge"),
        },
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda _req: httpx.Response(500))
        ),
        sleep_fn=lambda _s: None,
    )
    router = LLMRouter(settings=settings, nvidia_provider=provider, cache=None)
    with pytest.raises(ProviderConfigurationError):
        router.generate(
            LLMRequest(
                messages=[ChatMessage(role="user", content="Synthetic judge check")],
                data_class=DataClass.SYNTHETIC,
                role=ModelRole.JUDGE,
            )
        )
    router.close()
