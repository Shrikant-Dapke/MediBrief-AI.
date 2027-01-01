"""Unit tests for NVIDIA NIM live catalog discovery and synthetic structured-output probe."""

from __future__ import annotations

import httpx
from pydantic import SecretStr

from medibrief.config import MedibriefSettings
from medibrief.llm.discovery import inspect_nvidia_models
from medibrief.llm.providers.nvidia_nim import NvidiaNimProvider


def test_discovery_reports_unconfigured_without_api_key() -> None:
    settings = MedibriefSettings(_env_file=None, nvidia_api_key=None)  # type: ignore[call-arg]
    report = inspect_nvidia_models(settings=settings)
    assert report["configured"] is False
    assert report["total_count"] == 0
    assert report["error"] is None


def test_discovery_lists_filters_verifies_roles_and_probes_structured_output() -> None:
    fake_secret = "nvapi-DiscoverySecret123456"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "nvidia/live-model-a", "owned_by": "nvidia"},
                        {"id": "poolside/live-model-b", "owned_by": "poolside"},
                    ]
                },
            )
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "model": "nvidia/live-model-a",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": (
                                    '{"test_name": "ALT", "numeric_value": 42.0, "unit": "U/L"}'
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        return httpx.Response(404)

    settings = MedibriefSettings(
        _env_file=None,  # type: ignore[call-arg]
        nvidia_api_key=SecretStr(fake_secret),
        nvidia_extraction_model="nvidia/live-model-a",
        nvidia_writer_model="missing/stale-model",
    )
    provider = NvidiaNimProvider(
        api_key=settings.nvidia_api_key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _s: None,
    )

    report = inspect_nvidia_models(
        settings=settings,
        name_filter="nvidia",
        probe_structured_model="nvidia/live-model-a",
        provider=provider,
    )

    assert report["configured"] is True
    assert report["total_count"] == 2
    assert report["models"] == ["nvidia/live-model-a"]
    assert report["configured_roles"]["extraction"]["verified"] is True
    assert report["configured_roles"]["writer"]["verified"] is False
    assert report["structured_probe"]["in_catalog"] is True
    assert report["structured_probe"]["ok"] is True
    assert report["structured_probe"]["parsed_json"] == {
        "test_name": "ALT",
        "numeric_value": 42.0,
        "unit": "U/L",
    }
    assert fake_secret not in str(report)
