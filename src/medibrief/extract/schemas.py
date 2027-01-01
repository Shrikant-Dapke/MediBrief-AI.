"""Pydantic v2 Report Intermediate Representation (ReportIR) schemas for Medibrief AI.

Every clinical fact carries provenance (SourceSpan with page_num + normalized BBox),
confidence, certainty/hedging status, OCR warnings, and fail-closed DataClass defaulting
to DataClass.PRIVATE_REAL.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from medibrief.ingest.schemas import BBox, OCREngine
from medibrief.privacy.data_class import DataClass


class ReportType(StrEnum):
    """Canonical medical document classifications supported by Medibrief AI."""

    LAB_REPORT = "lab_report"
    RADIOLOGY = "radiology"
    PATHOLOGY = "pathology"
    DISCHARGE_SUMMARY = "discharge_summary"
    CLINICAL_NOTE = "clinical_note"
    MIXED = "mixed"
    NON_MEDICAL = "non_medical"
    UNREADABLE = "unreadable"


class LabFlag(StrEnum):
    """Deterministic laboratory result status computed strictly from printed report ranges."""

    NORMAL = "NORMAL"
    HIGH = "HIGH"
    LOW = "LOW"
    CRITICAL_HIGH = "CRITICAL_HIGH"
    CRITICAL_LOW = "CRITICAL_LOW"
    ABNORMAL_QUALITATIVE = "ABNORMAL_QUALITATIVE"
    NO_REFERENCE_RANGE = "NO_REFERENCE_RANGE"
    STRATIFIED_AMBIGUOUS = "STRATIFIED_AMBIGUOUS"
    INDETERMINATE = "INDETERMINATE"


class Comparator(StrEnum):
    """Value comparator printed on laboratory reports (e.g., TSH <0.05)."""

    LT = "<"
    LTE = "<="
    EQ = "="
    GTE = ">="
    GT = ">"


class CertaintyStatus(StrEnum):
    """Clinical certainty/assertion status preserved across extraction and medspaCy ConText."""

    PRESENT = "present"
    ABSENT = "absent"
    POSSIBLE = "possible"
    PAST = "past"
    CONDITIONAL = "conditional"


class UrgencyLevel(StrEnum):
    """Follow-up urgency classification for extracted clinical recommendations."""

    ROUTINE = "routine"
    PROMPT = "prompt"
    URGENT = "urgent"
    CRITICAL = "critical"


class SourceSpan(BaseModel):
    """Traceable document provenance linking a structured claim back to page + normalized bbox."""

    page_num: int = Field(ge=1)
    bbox: BBox | None = None
    text_excerpt: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ParsedReferenceRange(BaseModel):
    """Structured parse of the reference range printed on the uploaded report."""

    raw_text: str
    kind: Literal[
        "interval",
        "upper_bound",
        "lower_bound",
        "qualitative",
        "stratified",
        "unparseable",
    ]
    low: float | None = None
    high: float | None = None
    low_inclusive: bool = True
    high_inclusive: bool = True
    unit: str | None = None
    expected_qualitative: str | None = None
    matched_stratum: str | None = None
    strata_found: list[str] = Field(default_factory=list)


class LabResult(BaseModel):
    """Single laboratory measurement with deterministic flags, LOINC code, and bbox provenance."""

    test_name_raw: str
    test_name_normalized: str | None = None
    loinc_code: str | None = None
    loinc_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    raw_value: str
    numeric_value: float | None = None
    comparator: Comparator | None = None
    unit_raw: str | None = None
    unit_canonical: str | None = None
    ref_range_raw: str | None = None
    parsed_range: ParsedReferenceRange | None = None
    printed_flag: str | None = None
    computed_flag: LabFlag = LabFlag.INDETERMINATE
    is_critical: bool = False
    critical_rule_matched: str | None = None
    ocr_mismatch_warning: bool = False
    ocr_mismatch_detail: str | None = None
    warnings: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_span: SourceSpan | None = None


class ClinicalFinding(BaseModel):
    """Narrative clinical finding with medspaCy ConText hedging & negation preservation."""

    concept_raw: str
    concept_normalized: str | None = None
    status: CertaintyStatus = CertaintyStatus.PRESENT
    hedge_phrase: str | None = None
    negation_phrase: str | None = None
    context_modifiers: list[str] = Field(default_factory=list)
    context_engine: Literal["medspacy_context", "llm_only", "hybrid"] = "llm_only"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_span: SourceSpan | None = None


class Recommendation(BaseModel):
    """Extracted clinician or laboratory follow-up recommendation with provenance."""

    text: str
    urgency: UrgencyLevel = UrgencyLevel.ROUTINE
    source_span: SourceSpan | None = None


class MedicationMention(BaseModel):
    """Medication explicitly mentioned in the uploaded report (never prescribed by Medibrief AI)."""

    name: str
    dose_raw: str | None = None
    source_span: SourceSpan | None = None


class SafetyFlags(BaseModel):
    """Deterministic safety triggers computed from local rules without diagnostic claims."""

    has_critical_values: bool = False
    critical_items: list[str] = Field(default_factory=list)
    has_ocr_mismatch: bool = False
    ocr_mismatch_items: list[str] = Field(default_factory=list)
    has_missing_reference_ranges: bool = False
    missing_range_items: list[str] = Field(default_factory=list)
    has_stratified_ambiguous: bool = False
    has_hedged_findings: bool = False


class ReportIR(BaseModel):
    """Authoritative structured intermediate representation of an uploaded medical report.

    Fail-closed invariant: data_class defaults unconditionally to DataClass.PRIVATE_REAL.
    """

    schema_version: str = "2.0"
    document_id: str
    data_class: DataClass = DataClass.PRIVATE_REAL
    report_type: ReportType = ReportType.LAB_REPORT
    is_medical: bool = True
    ocr_engine_used: OCREngine = OCREngine.NONE
    ocr_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    patient_age_years: int | None = Field(default=None, ge=0, le=120)
    patient_sex: Literal["M", "F", "other"] | None = None
    lab_results: list[LabResult] = Field(default_factory=list)
    findings: list[ClinicalFinding] = Field(default_factory=list)
    impressions: list[str] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    medications: list[MedicationMention] = Field(default_factory=list)
    safety_flags: SafetyFlags = Field(default_factory=SafetyFlags)
    warnings: list[str] = Field(default_factory=list)
    classification_model: str | None = None
    extraction_model: str | None = None
    classification_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
