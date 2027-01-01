"""Typed request, response, role, and model metadata schemas for Medibrief AI NVIDIA NIM layer."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from medibrief.privacy.data_class import DataClass, resolve_effective_data_class


class ProviderName(StrEnum):
    """Approved LLM inference provider in Medibrief AI (NVIDIA NIM only)."""

    NVIDIA_NIM = "nvidia_nim"


class ModelRole(StrEnum):
    """Logical LLM role enabling configurable model assignments across NVIDIA NIM catalog."""

    CLASSIFICATION = "classification"
    EXTRACTION = "extraction"
    WRITER = "writer"
    PLANNING = "planning"
    JUDGE = "judge"


class StructuredOutputMode(StrEnum):
    """Structured JSON enforcement mode supported by OpenAI-compatible NVIDIA NIM endpoints."""

    JSON_SCHEMA = "json_schema"
    JSON_OBJECT = "json_object"
    PROMPT_ONLY = "prompt_only"


class ChatMessage(BaseModel):
    """Single chat message passed to NVIDIA NIM."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    """Provider-agnostic inference request with fail-closed privacy metadata.

    Defaults to DataClass.PRIVATE_REAL so unannotated requests are unconditionally blocked
    from NVIDIA NIM. Attach context_data_classes for every document, ReportIR, or
    conversation source used to build the prompt so taint propagation is automatic.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    messages: list[ChatMessage] = Field(min_length=1)
    role: ModelRole = ModelRole.WRITER
    data_class: DataClass = DataClass.PRIVATE_REAL
    context_data_classes: list[DataClass] = Field(default_factory=list)
    contains_private_context: bool = False
    model_override: str | None = None
    response_schema: type[BaseModel] | None = None
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    use_cache: bool = True

    def effective_data_class(self) -> DataClass:
        """Compute strictest DataClass across primary class and all context sources."""
        return resolve_effective_data_class(
            self.data_class,
            self.context_data_classes,
            contains_private_context=self.contains_private_context,
        )


class TokenUsage(BaseModel):
    """Normalized token usage reported by NVIDIA NIM."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class LLMResponse(BaseModel):
    """Normalized completion response returned by NVIDIA NIM."""

    content: str
    parsed_json: dict[str, Any] | None = None
    reasoning_content: str | None = None
    provider: ProviderName = ProviderName.NVIDIA_NIM
    model: str
    effective_data_class: DataClass
    usage: TokenUsage | None = None
    latency_ms: int = 0
    from_cache: bool = False
    raw_finish_reason: str | None = None


class ModelInfo(BaseModel):
    """Model metadata returned by live NVIDIA NIM GET /v1/models discovery."""

    id: str
    provider: ProviderName = ProviderName.NVIDIA_NIM
    owned_by: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
