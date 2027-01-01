"""Dedicated NVIDIA NIM OpenAI-compatible provider adapter with fail-closed privacy guards.

Endpoint specification verified against official NVIDIA NIM docs:
- Base URL: https://integrate.api.nvidia.com/v1
- Auth header: Authorization: Bearer <NVIDIA_API_KEY>
- Live model catalog: GET /v1/models
- Chat completions: POST /v1/chat/completions
- Structured output: OpenAI-standard response_format={"type": "json_schema", ...}
  (deprecated top-level guided_json is avoided)

CRITICAL PRIVACY INVARIANT (GATE 2 — PROVIDER BOUNDARY):
This adapter independently enforces fail-closed privacy checks before touching credentials
or making any network call. PRIVATE_REAL, CREDENTIALED, missing/unknown classifications,
tainted contexts, and contains_private_context=True requests are unconditionally rejected
with PrivacyViolationError and zero outbound HTTP traffic.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from medibrief.llm.exceptions import (
    LLMProviderError,
    ProviderAuthError,
    ProviderConfigurationError,
    ProviderModelNotFoundError,
    ProviderRateLimitError,
    ProviderUnavailableError,
    StructuredOutputError,
)
from medibrief.llm.providers.base import BaseLLMProvider
from medibrief.llm.types import (
    ChatMessage,
    LLMRequest,
    LLMResponse,
    ModelInfo,
    ModelRole,
    ProviderName,
    StructuredOutputMode,
    TokenUsage,
)
from medibrief.privacy.data_class import DataClass, assert_provider_allowed
from medibrief.privacy.redaction import redact_secrets

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$", re.IGNORECASE)


class _StructuredProbeSchema(BaseModel):
    """Minimal synthetic schema used to verify live NVIDIA NIM structured-output support."""

    test_name: str
    numeric_value: float
    unit: str


def _strip_json_fences(raw_text: str) -> str:
    match = _CODE_FENCE_RE.match(raw_text)
    return match.group(1).strip() if match else raw_text.strip()


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
        return parsed if parsed >= 0.0 else None
    except ValueError:
        return None


class NvidiaNimProvider(BaseLLMProvider):
    """NVIDIA NIM provider adapter — sole LLM provider for Medibrief AI (SYNTHETIC/PUBLIC only)."""

    def __init__(
        self,
        *,
        api_key: SecretStr | str | None,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        role_models: dict[ModelRole, str | None] | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        structured_output_mode: StructuredOutputMode = StructuredOutputMode.JSON_SCHEMA,
        verify_model_before_generate: bool = False,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if isinstance(api_key, str):
            cleaned = api_key.strip()
            self._api_key: SecretStr | None = SecretStr(cleaned) if cleaned else None
        else:
            self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._role_models: dict[ModelRole, str | None] = dict(role_models or {})
        self._timeout_seconds = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._structured_output_mode = structured_output_mode
        self._verify_model_before_generate = verify_model_before_generate
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout_seconds)
        self._sleep = sleep_fn
        self._cached_models: list[ModelInfo] | None = None

    def __repr__(self) -> str:
        return (
            f"NvidiaNimProvider(base_url={self._base_url!r}, "
            f"api_key_configured={self.has_api_key()}, "
            f"structured_output_mode={self._structured_output_mode.value!r})"
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    @property
    def provider_name(self) -> ProviderName:
        return ProviderName.NVIDIA_NIM

    def has_api_key(self) -> bool:
        return bool(self._api_key and self._api_key.get_secret_value().strip())

    def _raw_secret(self) -> str:
        if not self.has_api_key():
            raise ProviderConfigurationError(
                "NVIDIA_API_KEY is not configured. Set NVIDIA_API_KEY in .env or environment "
                "variables to use NVIDIA NIM for SYNTHETIC or PUBLIC workloads.",
                provider=self.provider_name.value,
            )
        assert self._api_key is not None
        return self._api_key.get_secret_value().strip()

    def _secret_tuple(self) -> tuple[str, ...]:
        if self._api_key is None:
            return ()
        val = self._api_key.get_secret_value().strip()
        return (val,) if val else ()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._raw_secret()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def resolve_model(self, role: ModelRole, override: str | None = None) -> str:
        """Resolve configured NVIDIA NIM model ID without assuming unverified defaults."""
        if override and override.strip():
            return override.strip()
        configured = self._role_models.get(role)
        if configured and configured.strip():
            return configured.strip()
        raise ProviderConfigurationError(
            (
                f"No NVIDIA NIM model ID is configured for role '{role.value}'. "
                "Do not assume an unverified model identifier; run "
                "`python -m medibrief.llm.discovery` to inspect live /v1/models and set "
                f"NVIDIA_{role.value.upper()}_MODEL in your environment."
            ),
            provider=self.provider_name.value,
        )

    def is_configured_for_role(self, role: ModelRole, override: str | None = None) -> bool:
        if not self.has_api_key():
            return False
        if override and override.strip():
            return True
        configured = self._role_models.get(role)
        return bool(configured and configured.strip())

    def list_models(self, *, force_refresh: bool = False) -> list[ModelInfo]:
        """Query live GET /v1/models on NVIDIA NIM to discover active model identifiers."""
        if self._cached_models is not None and not force_refresh:
            return list(self._cached_models)

        url = f"{self._base_url}/models"
        secrets = self._secret_tuple()
        try:
            response = self._client.get(
                url,
                headers=self._headers(),
                timeout=self._timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                f"NVIDIA NIM /v1/models request timed out: {exc}",
                provider=self.provider_name.value,
                extra_secrets=secrets,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                f"NVIDIA NIM /v1/models network error: {exc}",
                provider=self.provider_name.value,
                extra_secrets=secrets,
            ) from exc

        self._raise_for_http_error(response, model_id=None)

        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderUnavailableError(
                "NVIDIA NIM /v1/models returned invalid JSON.",
                provider=self.provider_name.value,
                status_code=response.status_code,
                extra_secrets=secrets,
            ) from exc

        items = payload.get("data", []) if isinstance(payload, dict) else []
        models: list[ModelInfo] = []
        for entry in items:
            if isinstance(entry, dict) and entry.get("id"):
                models.append(
                    ModelInfo(
                        id=str(entry["id"]),
                        provider=ProviderName.NVIDIA_NIM,
                        owned_by=entry.get("owned_by"),
                        metadata={k: v for k, v in entry.items() if k not in {"id", "owned_by"}},
                    )
                )
        self._cached_models = models
        return list(models)

    def verify_model(self, model_id: str, *, force_refresh: bool = False) -> bool:
        """Return True if model_id is present in the live NVIDIA NIM /v1/models catalog."""
        models = self.list_models(force_refresh=force_refresh)
        return any(m.id == model_id for m in models)

    def verify_structured_output(self, model_id: str) -> LLMResponse:
        """Probe structured JSON-schema compatibility on a strictly SYNTHETIC toy input."""
        probe = LLMRequest(
            messages=[
                ChatMessage(
                    role="system",
                    content=(
                        "Extract the synthetic lab test into JSON matching the requested schema. "
                        "Return only valid JSON."
                    ),
                ),
                ChatMessage(
                    role="user",
                    content="Synthetic sample lab row: ALT 42 U/L.",
                ),
            ],
            role=ModelRole.EXTRACTION,
            data_class=DataClass.SYNTHETIC,
            model_override=model_id,
            response_schema=_StructuredProbeSchema,
            temperature=0.0,
            max_tokens=512,
            use_cache=False,
        )
        return self.generate(probe)

    def health_check(self) -> bool:
        """Check live connectivity and API key validity against GET /v1/models."""
        if not self.has_api_key():
            return False
        try:
            self.list_models(force_refresh=True)
            return True
        except LLMProviderError:
            return False

    def _build_payload(self, request: LLMRequest, model_id: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
            "stream": False,
        }

        if request.response_schema is not None:
            if self._structured_output_mode == StructuredOutputMode.JSON_SCHEMA:
                schema_name = re.sub(
                    r"[^a-zA-Z0-9_-]", "_", request.response_schema.__name__
                ).lower()
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": request.response_schema.model_json_schema(),
                        "strict": True,
                    },
                }
            elif self._structured_output_mode == StructuredOutputMode.JSON_OBJECT:
                payload["response_format"] = {"type": "json_object"}
        return payload

    def _raise_for_http_error(self, response: httpx.Response, *, model_id: str | None) -> None:
        if response.status_code < 400:
            return

        secrets = self._secret_tuple()
        body_snippet = redact_secrets(response.text[:400], secrets)
        status = response.status_code

        if status in (401, 403):
            raise ProviderAuthError(
                f"NVIDIA NIM authentication failed (HTTP {status}): {body_snippet}",
                provider=self.provider_name.value,
                status_code=status,
                extra_secrets=secrets,
            )
        if status == 404:
            target = f" '{model_id}'" if model_id else ""
            raise ProviderModelNotFoundError(
                (
                    f"NVIDIA NIM model{target} was not found (HTTP 404). "
                    f"Verify live model availability via GET /v1/models. Detail: {body_snippet}"
                ),
                provider=self.provider_name.value,
                status_code=status,
                extra_secrets=secrets,
            )
        if status == 429:
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            raise ProviderRateLimitError(
                f"NVIDIA NIM rate limit exceeded (HTTP 429): {body_snippet}",
                provider=self.provider_name.value,
                status_code=429,
                retry_after_seconds=retry_after,
                extra_secrets=secrets,
            )
        if status >= 500:
            raise ProviderUnavailableError(
                f"NVIDIA NIM server error (HTTP {status}): {body_snippet}",
                provider=self.provider_name.value,
                status_code=status,
                extra_secrets=secrets,
            )
        raise LLMProviderError(
            f"NVIDIA NIM request rejected (HTTP {status}): {body_snippet}",
            provider=self.provider_name.value,
            status_code=status,
            extra_secrets=secrets,
        )

    @staticmethod
    def _validate_structured_output(
        content: str,
        schema: type[BaseModel],
        extra_secrets: tuple[str, ...],
    ) -> dict[str, Any]:
        cleaned = _strip_json_fences(content)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise StructuredOutputError(
                f"NVIDIA NIM returned invalid JSON for schema {schema.__name__}: {exc}",
                provider=ProviderName.NVIDIA_NIM.value,
                extra_secrets=extra_secrets,
            ) from exc

        try:
            validated = schema.model_validate(parsed)
        except ValidationError as exc:
            raise StructuredOutputError(
                f"NVIDIA NIM JSON failed {schema.__name__} validation: {exc}",
                provider=ProviderName.NVIDIA_NIM.value,
                extra_secrets=extra_secrets,
            ) from exc
        return validated.model_dump(mode="python")

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a chat completion on NVIDIA NIM after enforcing fail-closed privacy checks."""
        # GATE 2 (Provider Boundary): Unconditionally block PRIVATE_REAL / CREDENTIALED
        # before accessing credentials or initiating any network I/O.
        effective_class = assert_provider_allowed(
            self.provider_name,
            request.data_class,
            context_classes=request.context_data_classes,
            contains_private_context=request.contains_private_context,
        )

        # Ensure credentials and model ID are explicitly configured.
        headers = self._headers()
        model_id = self.resolve_model(request.role, request.model_override)
        secrets = self._secret_tuple()

        if self._verify_model_before_generate and not self.verify_model(model_id):
            raise ProviderModelNotFoundError(
                (
                    f"Configured NVIDIA NIM model '{model_id}' is not listed in live /v1/models. "
                    "Inspect active models with `python -m medibrief.llm.discovery`."
                ),
                provider=self.provider_name.value,
                status_code=404,
                extra_secrets=secrets,
            )

        url = f"{self._base_url}/chat/completions"
        payload = self._build_payload(request, model_id)
        start_time = time.perf_counter()

        last_error: LLMProviderError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self._timeout_seconds,
                )
            except httpx.TimeoutException as exc:
                last_error = ProviderUnavailableError(
                    f"NVIDIA NIM request timed out for model '{model_id}': {exc}",
                    provider=self.provider_name.value,
                    extra_secrets=secrets,
                )
                if attempt < self._max_retries:
                    self._sleep(0.5 * (2**attempt))
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                last_error = ProviderUnavailableError(
                    f"NVIDIA NIM connection error for model '{model_id}': {exc}",
                    provider=self.provider_name.value,
                    extra_secrets=secrets,
                )
                if attempt < self._max_retries:
                    self._sleep(0.5 * (2**attempt))
                    continue
                raise last_error from exc

            if response.status_code == 429:
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                # Avoid hammering NIM endpoints when a long cooldown is signaled.
                if (
                    attempt < self._max_retries
                    and retry_after is not None
                    and retry_after <= 5.0
                ):
                    logger.warning(
                        "NVIDIA NIM HTTP 429 for model=%s; waiting %.2fs before retry %d/%d.",
                        model_id,
                        retry_after,
                        attempt + 1,
                        self._max_retries,
                    )
                    self._sleep(retry_after)
                    continue
                self._raise_for_http_error(response, model_id=model_id)

            if response.status_code >= 500:
                if attempt < self._max_retries:
                    self._sleep(0.5 * (2**attempt))
                    continue
                self._raise_for_http_error(response, model_id=model_id)

            self._raise_for_http_error(response, model_id=model_id)

            try:
                body = response.json()
            except ValueError as exc:
                raise ProviderUnavailableError(
                    "NVIDIA NIM chat completion returned non-JSON body.",
                    provider=self.provider_name.value,
                    status_code=response.status_code,
                    extra_secrets=secrets,
                ) from exc

            choices = body.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise ProviderUnavailableError(
                    "NVIDIA NIM response did not contain any completion choices.",
                    provider=self.provider_name.value,
                    status_code=response.status_code,
                    extra_secrets=secrets,
                )

            message = choices[0].get("message") or {}
            content = message.get("content")
            reasoning = message.get("reasoning_content")
            finish_reason = choices[0].get("finish_reason")
            if not isinstance(content, str):
                if finish_reason == "length" and isinstance(reasoning, str) and reasoning:
                    raise StructuredOutputError(
                        (
                            f"NVIDIA NIM model '{model_id}' exhausted max_tokens="
                            f"{request.max_tokens} inside reasoning_content before emitting "
                            "final message content. Increase max_tokens for reasoning models."
                        ),
                        provider=self.provider_name.value,
                        status_code=response.status_code,
                        extra_secrets=secrets,
                    )
                raise ProviderUnavailableError(
                    "NVIDIA NIM completion choice missing string message content.",
                    provider=self.provider_name.value,
                    status_code=response.status_code,
                    extra_secrets=secrets,
                )

            parsed_json: dict[str, Any] | None = None
            if request.response_schema is not None:
                parsed_json = self._validate_structured_output(
                    content, request.response_schema, secrets
                )

            raw_usage = body.get("usage")
            usage = (
                TokenUsage(
                    prompt_tokens=raw_usage.get("prompt_tokens"),
                    completion_tokens=raw_usage.get("completion_tokens"),
                    total_tokens=raw_usage.get("total_tokens"),
                )
                if isinstance(raw_usage, dict)
                else None
            )

            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            return LLMResponse(
                content=content,
                parsed_json=parsed_json,
                reasoning_content=reasoning if isinstance(reasoning, str) else None,
                provider=ProviderName.NVIDIA_NIM,
                model=str(body.get("model") or model_id),
                effective_data_class=effective_class,
                usage=usage,
                latency_ms=elapsed_ms,
                from_cache=False,
                raw_finish_reason=finish_reason,
            )

        assert last_error is not None
        raise last_error
