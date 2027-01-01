"""Typed exceptions for Medibrief AI LLM providers and routing."""

from __future__ import annotations

from collections.abc import Iterable

from medibrief.privacy.redaction import redact_secrets


class LLMProviderError(RuntimeError):
    """Base error for provider failures, automatically scrubbing credentials from messages."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        extra_secrets: Iterable[str] = (),
    ) -> None:
        safe_message = redact_secrets(message, extra_secrets)
        super().__init__(safe_message)
        self.provider = provider
        self.status_code = status_code


class ProviderConfigurationError(LLMProviderError):
    """Raised when a provider lacks required configuration (e.g. API key or verified model ID)."""


class ProviderAuthError(LLMProviderError):
    """Raised on HTTP 401/403 authentication or authorization errors."""


class ProviderModelNotFoundError(LLMProviderError):
    """Raised when the requested model ID does not exist or is unavailable on the provider."""


class ProviderRateLimitError(LLMProviderError):
    """Raised when HTTP 429 rate-limit or developer-credit throttling occurs."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = 429,
        retry_after_seconds: float | None = None,
        extra_secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            status_code=status_code,
            extra_secrets=extra_secrets,
        )
        self.retry_after_seconds = retry_after_seconds


class ProviderUnavailableError(LLMProviderError):
    """Raised when a provider endpoint is unreachable, times out, or returns HTTP 5xx."""


class StructuredOutputError(LLMProviderError):
    """Raised when a provider returns malformed JSON or violates the requested Pydantic schema."""
