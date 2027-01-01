"""Fail-closed single-provider LLM router for Medibrief AI (NVIDIA NIM only).

Privacy & Routing Policy:
- SYNTHETIC / PUBLIC:
    * Dispatched to NVIDIA NIM (the sole LLM provider in Medibrief AI).
    * Non-private PromptCache permitted.
    * Errors propagate cleanly as typed LLMProviderError subclasses (no silent fallback).
- CREDENTIALED / PRIVATE_REAL (or missing/unknown/tainted/contains_private_context=True):
    * HARD REJECTED with PrivacyViolationError at Gate 1 (router boundary) BEFORE any
      cache lookup, provider call, or network I/O.
    * NvidiaNimProvider independently enforces Gate 2 at the provider boundary.
    * Zero automatic fallback, zero silent privacy downgrade, zero cache bypass.
"""

from __future__ import annotations

from medibrief.config import MedibriefSettings
from medibrief.llm.cache import PromptCache
from medibrief.llm.exceptions import ProviderConfigurationError
from medibrief.llm.providers.base import BaseLLMProvider
from medibrief.llm.providers.nvidia_nim import NvidiaNimProvider
from medibrief.llm.types import (
    LLMRequest,
    LLMResponse,
    ModelRole,
    ProviderName,
    StructuredOutputMode,
)
from medibrief.privacy.data_class import DataClass, assert_provider_allowed


class LLMRouter:
    """Routes permitted SYNTHETIC/PUBLIC requests to NVIDIA NIM with fail-closed privacy."""

    def __init__(
        self,
        *,
        settings: MedibriefSettings,
        nvidia_provider: BaseLLMProvider,
        cache: PromptCache | None = None,
    ) -> None:
        self._settings = settings
        self._nvidia = nvidia_provider
        self._cache = cache

    @classmethod
    def from_settings(
        cls,
        settings: MedibriefSettings | None = None,
        *,
        enable_cache: bool = True,
    ) -> LLMRouter:
        """Instantiate an NVIDIA-NIM-only LLMRouter and non-private PromptCache."""
        cfg = settings or MedibriefSettings()
        nvidia = NvidiaNimProvider(
            api_key=cfg.nvidia_api_key,
            base_url=cfg.nvidia_nim_base_url,
            role_models={
                ModelRole.CLASSIFICATION: cfg.nvidia_model_for_role("classification"),
                ModelRole.EXTRACTION: cfg.nvidia_model_for_role("extraction"),
                ModelRole.WRITER: cfg.nvidia_model_for_role("writer"),
                ModelRole.PLANNING: cfg.nvidia_model_for_role("planning"),
                ModelRole.JUDGE: cfg.nvidia_model_for_role("judge"),
            },
            timeout_seconds=cfg.nvidia_timeout_seconds,
            max_retries=cfg.nvidia_max_retries,
            structured_output_mode=StructuredOutputMode(cfg.nvidia_structured_output_mode),
            verify_model_before_generate=cfg.nvidia_verify_model_before_generate,
        )
        cache = PromptCache(cfg.cache_path) if enable_cache else None
        return cls(settings=cfg, nvidia_provider=nvidia, cache=cache)

    @property
    def provider(self) -> BaseLLMProvider:
        """Return the configured NVIDIA NIM provider adapter."""
        return self._nvidia

    def validate_request_privacy(self, request: LLMRequest) -> DataClass:
        """Enforce Gate 1 fail-closed privacy check at the router boundary."""
        return assert_provider_allowed(
            ProviderName.NVIDIA_NIM,
            request.data_class,
            context_classes=request.context_data_classes,
            contains_private_context=request.contains_private_context,
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Enforce fail-closed privacy, check non-private cache, and call NVIDIA NIM."""
        # GATE 1 (Router Boundary): Reject PRIVATE_REAL / CREDENTIALED / tainted requests
        # before any cache access, model resolution, or provider call.
        effective_class = self.validate_request_privacy(request)

        if not self._settings.enable_nvidia_nim:
            raise ProviderConfigurationError(
                "NVIDIA NIM inference is disabled (ENABLE_NVIDIA_NIM=false). "
                "No fallback LLM provider exists.",
                provider=ProviderName.NVIDIA_NIM.value,
            )

        target_model = self._nvidia.resolve_model(request.role, request.model_override)

        if self._cache is not None and self._cache.is_cacheable(effective_class):
            cached = self._cache.get(
                ProviderName.NVIDIA_NIM, target_model, request, effective_class
            )
            if cached is not None:
                return cached

        # GATE 2 runs independently inside NvidiaNimProvider.generate().
        response = self._nvidia.generate(request)

        if self._cache is not None and self._cache.is_cacheable(effective_class):
            self._cache.set(response.provider, target_model, request, response)
        return response

    def close(self) -> None:
        if isinstance(self._nvidia, NvidiaNimProvider):
            self._nvidia.close()
        if self._cache is not None:
            self._cache.close()
