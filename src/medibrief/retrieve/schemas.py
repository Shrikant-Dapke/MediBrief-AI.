"""Typed schemas for local concept-anchored hybrid RAG evidence and provenance auditing."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from medibrief.kb.schemas import SourceType


class RetrievalMode(StrEnum):
    """Supported retrieval execution modes for production and ablation benchmarking."""

    BM25 = "bm25"
    DENSE = "dense"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_RERANKED = "hybrid_reranked"


class EvidenceStatus(StrEnum):
    """Explicit quality/consistency status of retrieved general educational evidence."""

    GROUNDED = "grounded"
    LOW_CONFIDENCE = "low_confidence"
    MISSING = "missing"
    CONFLICTING = "conflicting"
    OUTDATED = "outdated"


class LocalRetrievalPrivacyError(PermissionError):
    """Raised if retrieval configuration violates the strict local-only privacy boundary."""


class EvidencePassage(BaseModel):
    """Single verbatim educational passage with full attribution, scores, and staleness flags."""

    chunk_id: str
    doc_id: str
    source_id: str
    source_type: SourceType
    title: str
    publisher: str
    source_url: str | None = None
    published_or_updated_date: str | None = None
    license_notice: str
    passage_text: str
    token_count: int = Field(ge=1)
    loinc_codes: list[str] = Field(default_factory=list)
    bm25_rank: int | None = None
    dense_rank: int | None = None
    exact_loinc_match: bool = False
    rrf_score: float = 0.0
    rerank_logit: float | None = None
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    is_outdated: bool = False
    staleness_note: str | None = None
    evidence_scope: Literal["general_educational"] = "general_educational"
    cannot_override_report_facts: Literal[True] = True


class EvidenceConflict(BaseModel):
    """Explicit record of conflicting educational statements across two retrieved passages."""

    chunk_id_a: str
    chunk_id_b: str
    source_a: str
    source_b: str
    conflict_type: Literal["numeric_threshold_divergence", "polarity_divergence"]
    detail: str


class ConceptGroundingBundle(BaseModel):
    """Concept-anchored general educational evidence bundle returned to downstream synthesis.

    Explicitly separates general educational knowledge (`evidence_scope="general_educational"`)
    from patient-specific ReportIR findings and forbids overriding deterministic clinical rules.
    """

    concept_query: str
    normalized_query: str
    loinc_code: str | None = None
    canonical_name: str | None = None
    status: EvidenceStatus
    passages: list[EvidencePassage] = Field(default_factory=list)
    conflicts: list[EvidenceConflict] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    total_tokens: int = Field(default=0, ge=0)
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RRF
    rerank_triggered: bool = False
    rerank_reason: str | None = None
    evidence_scope: Literal["general_educational"] = "general_educational"
    patient_fact_override_forbidden: Literal[True] = True
    latency_ms: int = Field(default=0, ge=0)
