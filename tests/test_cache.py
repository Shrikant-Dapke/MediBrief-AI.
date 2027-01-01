"""Unit tests for PromptCache privacy isolation and deterministic key generation."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from medibrief.llm.cache import PromptCache
from medibrief.llm.types import ChatMessage, LLMRequest, LLMResponse, ProviderName
from medibrief.privacy.data_class import DataClass


class SchemaA(BaseModel):
    a: str


class SchemaB(BaseModel):
    b: int


def test_prompt_cache_never_caches_private_or_credentialed_data(tmp_path: Path) -> None:
    cache = PromptCache(tmp_path / "cache")
    assert cache.is_cacheable(DataClass.SYNTHETIC) is True
    assert cache.is_cacheable(DataClass.PUBLIC) is True
    assert cache.is_cacheable(DataClass.PRIVATE_REAL) is False
    assert cache.is_cacheable(DataClass.CREDENTIALED) is False

    priv_req = LLMRequest(
        messages=[ChatMessage(role="user", content="Private patient value")],
        data_class=DataClass.PRIVATE_REAL,
    )
    priv_resp = LLMResponse(
        content="Should never cache",
        provider=ProviderName.NVIDIA_NIM,
        model="verified/model",
        effective_data_class=DataClass.PRIVATE_REAL,
    )
    assert cache.set(ProviderName.NVIDIA_NIM, "verified/model", priv_req, priv_resp) is False
    assert (
        cache.get(ProviderName.NVIDIA_NIM, "verified/model", priv_req, DataClass.PRIVATE_REAL)
        is None
    )

    tainted_req = LLMRequest(
        messages=[ChatMessage(role="user", content="Tainted synthetic")],
        data_class=DataClass.SYNTHETIC,
        contains_private_context=True,
    )
    syn_resp = LLMResponse(
        content="Should never cache",
        provider=ProviderName.NVIDIA_NIM,
        model="verified/model",
        effective_data_class=DataClass.SYNTHETIC,
    )
    assert cache.set(ProviderName.NVIDIA_NIM, "verified/model", tainted_req, syn_resp) is False
    assert (
        cache.get(ProviderName.NVIDIA_NIM, "verified/model", tainted_req, DataClass.SYNTHETIC)
        is None
    )
    cache.close()


def test_prompt_cache_keys_distinguish_schemas_and_return_hits(tmp_path: Path) -> None:
    cache = PromptCache(tmp_path / "cache")
    req_a = LLMRequest(
        messages=[ChatMessage(role="user", content="Extract")],
        data_class=DataClass.SYNTHETIC,
        response_schema=SchemaA,
    )
    req_b = LLMRequest(
        messages=[ChatMessage(role="user", content="Extract")],
        data_class=DataClass.SYNTHETIC,
        response_schema=SchemaB,
    )
    key_a = cache.build_key(ProviderName.NVIDIA_NIM, "m1", req_a)
    key_b = cache.build_key(ProviderName.NVIDIA_NIM, "m1", req_b)
    assert key_a != key_b

    resp_a = LLMResponse(
        content='{"a": "ok"}',
        parsed_json={"a": "ok"},
        provider=ProviderName.NVIDIA_NIM,
        model="m1",
        effective_data_class=DataClass.SYNTHETIC,
    )
    assert cache.set(ProviderName.NVIDIA_NIM, "m1", req_a, resp_a) is True
    hit = cache.get(ProviderName.NVIDIA_NIM, "m1", req_a, DataClass.SYNTHETIC)
    assert hit is not None
    assert hit.from_cache is True
    assert hit.parsed_json == {"a": "ok"}
    assert cache.get(ProviderName.NVIDIA_NIM, "m1", req_b, DataClass.SYNTHETIC) is None
    cache.close()
