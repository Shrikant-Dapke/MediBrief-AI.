"""Typed schemas for Medibrief AI's turn intent, deterministic planning, and provenance."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from medibrief.privacy.data_class import DataClass
from medibrief.retrieve.schemas import ConceptGroundingBundle


class TurnIntent(StrEnum):
    """Classified user intent for multi-turn medical document conversations."""

    FULL_EXPLANATION = "full_explanation"
    FOLLOWUP_CONCEPT = "followup_concept"
    GENERAL_EDUCATION = "general_education"
    OUT_OF_SCOPE = "out_of_scope"


class IntentClassification(BaseModel):
    """Deterministic classification of a user message in conversation context."""

    intent: TurnIntent
    reason: str
    target_concepts: list[str] = Field(default_factory=list)
    out_of_scope_category: str | None = None


class PlanItem(BaseModel):
    """Single traceable clinical fact planned from authoritative ReportIR."""

    item_id: str
    category: Literal[
        "critical_lab",
        "abnormal_lab",
        "normal_lab",
        "ocr_mismatch",
        "missing_range",
        "stratified_ambiguous",
        "hedged_finding",
        "clinical_finding",
        "recommendation",
    ]
    label: str
    required_in_explanation: bool = True
    report_fact_summary: str
    concept_key: str | None = None
    expected_value_raw: str | None = None
    expected_aliases: list[str] = Field(default_factory=list)
    page_num: int | None = None
    is_critical: bool = False
    is_ocr_mismatch: bool = False
    is_missing_range: bool = False


class ProvenanceRecord(BaseModel):
    """End-to-end citation linking output statements to ReportIR or local KB passages."""

    citation_id: str
    provenance_type: Literal["report_ir", "general_educational"]
    label: str
    page_num: int | None = None
    bbox_summary: str | None = None
    chunk_id: str | None = None
    doc_id: str | None = None
    source_id: str | None = None
    publisher: str | None = None
    source_url: str | None = None
    published_or_updated_date: str | None = None
    evidence_status: str | None = None
    is_outdated: bool = False


class TurnPlan(BaseModel):
    """Deterministic pre-writing checklist, safety triggers, and provenance bundle."""

    intent: TurnIntent
    user_message: str
    data_class: DataClass = DataClass.PRIVATE_REAL
    required_items: list[PlanItem] = Field(default_factory=list)
    optional_items: list[PlanItem] = Field(default_factory=list)
    safety_banners: list[str] = Field(default_factory=list)
    doctor_questions: list[str] = Field(default_factory=list)
    provenance_records: list[ProvenanceRecord] = Field(default_factory=list)
    educational_bundles: dict[str, ConceptGroundingBundle] = Field(default_factory=dict)
    hedged_findings_to_preserve: list[dict[str, str]] = Field(default_factory=list)
    has_critical_values: bool = False
    has_ocr_mismatch: bool = False
    has_conflicting_evidence: bool = False
    has_missing_evidence: bool = False


class GeneratedExplanation(BaseModel):
    """Output of the Grounded Writer or Deterministic Safe Fallback with provenance."""

    markdown_text: str
    provenance_records: list[ProvenanceRecord] = Field(default_factory=list)
    provider_used: str | None = None
    model_used: str | None = None
    from_cache: bool = False
    used_fallback: bool = False
    fallback_reason: str | None = None
    latency_ms: int = Field(default=0, ge=0)
