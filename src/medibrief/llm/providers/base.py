"""Abstract LLM provider contract for Medibrief AI (implemented by NvidiaNimProvider)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from medibrief.llm.types import LLMRequest, LLMResponse, ModelInfo, ModelRole, ProviderName


class BaseLLMProvider(ABC):
    """Contract for Medibrief AI's LLM provider boundary (NVIDIA NIM)."""

    @property
    @abstractmethod
    def provider_name(self) -> ProviderName:
        """Canonical provider identifier."""

    @abstractmethod
    def resolve_model(self, role: ModelRole, override: str | None = None) -> str:
        """Resolve the configured model identifier for a logical role or explicit override."""

    @abstractmethod
    def is_configured_for_role(self, role: ModelRole, override: str | None = None) -> bool:
        """Return True if credentials and a model ID are configured for this role."""

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute an inference request and return a normalized LLMResponse."""

    @abstractmethod
    def list_models(self, *, force_refresh: bool = False) -> list[ModelInfo]:
        """Discover currently available model identifiers from GET /v1/models."""

    @abstractmethod
    def verify_model(self, model_id: str, *, force_refresh: bool = False) -> bool:
        """Verify whether a given model ID exists in the live provider catalog."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the provider endpoint is reachable and authenticated."""
