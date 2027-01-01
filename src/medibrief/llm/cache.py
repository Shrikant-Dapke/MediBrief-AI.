"""Deterministic prompt-hash cache strictly restricted to SYNTHETIC and PUBLIC datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from diskcache import Cache

from medibrief.llm.types import LLMRequest, LLMResponse, ProviderName
from medibrief.privacy.data_class import CLOUD_PERMITTED_CLASSES, DataClass


class PromptCache:
    """Disk-backed SHA-256 prompt cache that never caches PRIVATE_REAL or CREDENTIALED data."""

    def __init__(
        self,
        cache_dir: Path | str,
        *,
        expire_seconds: int = 7 * 24 * 3600,
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._expire_seconds = expire_seconds
        self._cache = Cache(str(self._cache_dir))

    @staticmethod
    def is_cacheable(data_class: DataClass) -> bool:
        """Return True strictly for SYNTHETIC and PUBLIC datasets (never private/credentialed)."""
        return data_class in CLOUD_PERMITTED_CLASSES

    @staticmethod
    def build_key(
        provider: ProviderName,
        model: str,
        request: LLMRequest,
    ) -> str:
        """Build a deterministic SHA-256 cache key for the inference request."""
        schema_dict: dict[str, Any] | None = (
            request.response_schema.model_json_schema()
            if request.response_schema is not None
            else None
        )
        payload = {
            "provider": provider.value,
            "model": model,
            "role": request.role.value,
            "messages": [msg.model_dump() for msg in request.messages],
            "schema": schema_dict,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(
        self,
        provider: ProviderName,
        model: str,
        request: LLMRequest,
        effective_data_class: DataClass,
    ) -> LLMResponse | None:
        """Fetch a cached response strictly for SYNTHETIC or PUBLIC requests."""
        if (
            not request.use_cache
            or request.contains_private_context
            or not self.is_cacheable(effective_data_class)
        ):
            return None
        key = self.build_key(provider, model, request)
        raw = self._cache.get(key)
        if raw is None:
            return None
        response = LLMResponse.model_validate(raw)
        return response.model_copy(update={"from_cache": True})

    def set(
        self,
        provider: ProviderName,
        model: str,
        request: LLMRequest,
        response: LLMResponse,
    ) -> bool:
        """Persist a response in cache strictly for SYNTHETIC or PUBLIC requests."""
        if (
            not request.use_cache
            or request.contains_private_context
            or not self.is_cacheable(response.effective_data_class)
        ):
            return False
        key = self.build_key(provider, model, request)
        self._cache.set(key, response.model_dump(mode="json"), expire=self._expire_seconds)
        return True

    def clear(self) -> None:
        """Clear all entries from the cache directory."""
        self._cache.clear()

    def close(self) -> None:
        """Close underlying SQLite/diskcache handles cleanly."""
        self._cache.close()
