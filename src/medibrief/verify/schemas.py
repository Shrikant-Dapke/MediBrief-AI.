"""Typed schemas for Medibrief AI's 6-stage local Verify-Before-Show gate."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class CheckStatus(StrEnum):
    """Outcome of an individual local verification stage."""

    PASS = "pass"  # noqa: S105
    HARD_FAIL = "hard_fail"
    SOFT_WARN = "soft_warn"


class ClaimLabel(StrEnum):
    """NLI faithfulness verdict for an atomic factual claim."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"
    UNCERTAIN = "uncertain"
    NON_FACTUAL = "non_factual"


class ClaimSourceScope(StrEnum):
    """Distinguishes patient-specific report statements from general educational context."""

    PATIENT_SPECIFIC = "patient_specific"
    GENERAL_EDUCATIONAL = "general_educational"
    SAFETY_OR_QUESTION = "safety_or_question"


class LocalNLIVerifierPrivacyError(PermissionError):
    """Raised if an NLI verifier is configured with a remote/external API URL."""


class StageResult(BaseModel):
    """Audit output for one verification stage."""

    stage_name: str
    status: CheckStatus
    failures: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class ClaimAudit(BaseModel):
    """Traceable per-claim NLI audit (never silently rewrites clinical facts)."""

    sentence: str
    scope: ClaimSourceScope
    label: ClaimLabel
    entailment_score: float = Field(default=0.0, ge=0.0, le=1.0)
    contradiction_score: float = Field(default=0.0, ge=0.0, le=1.0)
    neutral_score: float = Field(default=0.0, ge=0.0, le=1.0)
    matched_premise_id: str | None = None
    matched_premise_excerpt: str | None = None
    reason: str = ""


class VerificationResult(BaseModel):
    """Aggregate verdict of all 6 local Verify-Before-Show checks."""

    passed: bool
    hard_failures: list[str] = Field(default_factory=list)
    soft_warnings: list[str] = Field(default_factory=list)
    retry_feedback: list[str] = Field(default_factory=list)
    stages: dict[str, StageResult] = Field(default_factory=dict)
    claim_audits: list[ClaimAudit] = Field(default_factory=list)
    fkgl_score: float | None = None
    latency_ms: int = Field(default=0, ge=0)
    nli_latency_ms: int = Field(default=0, ge=0)
