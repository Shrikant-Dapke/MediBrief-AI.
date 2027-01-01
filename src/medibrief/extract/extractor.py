"""NVIDIA NIM structured extraction (ModelRole.EXTRACTION) and Milestone 2 ReportIR pipeline.

Orchestrates:
1. Document Classification via NVIDIA NIM (ModelRole.CLASSIFICATION -> Nemotron 3 Ultra).
2. Structured JSON-Schema Extraction via NVIDIA NIM (ModelRole.EXTRACTION -> Laguna XS 2.1).
3. Local Bounding-Box Provenance Attachment (page_num + normalized BBox).
4. Local LOINC & Indian/US Lab Alias Normalization + rapidfuzz.
5. Local medspaCy ConText Hedging & Negation Preservation (SAFE-03).
6. Local Deterministic Clinical Rules (pint units, printed ranges, critical_values.yaml,
   OCR integrity cross-check, and SafetyFlags).

Non-negotiable privacy enforcement:
- Only SYNTHETIC and PUBLIC documents may call NVIDIA NIM.
- PRIVATE_REAL and CREDENTIALED documents raise PrivacyViolationError at both Gate 1
  (LLMRouter) and Gate 2 (NvidiaNimProvider) with zero outbound network requests.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from medibrief.extract.classifier import ClassificationOutcome, DocumentClassifier
from medibrief.extract.provenance import attach_report_provenance
from medibrief.extract.schemas import (
    CertaintyStatus,
    ClinicalFinding,
    Comparator,
    LabResult,
    MedicationMention,
    Recommendation,
    ReportIR,
    ReportType,
    UrgencyLevel,
)
from medibrief.ingest.schemas import IngestedDocument
from medibrief.llm.exceptions import StructuredOutputError
from medibrief.llm.router import LLMRouter
from medibrief.llm.types import ChatMessage, LLMRequest, ModelRole
from medibrief.privacy.data_class import DataClass
from medibrief.privacy.presidio_filter import ScrubbedDocument
from medibrief.rules.engine import DeterministicClinicalRulesEngine
from medibrief.terms.context_nlp import ClinicalContextAnalyzer


class _StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RawExtractedLabRow(_StrictSchema):
    test_name_raw: str
    raw_value: str
    numeric_value: float | None
    comparator: Literal["<", "<=", "=", ">=", ">"] | None
    unit_raw: str | None
    ref_range_raw: str | None
    printed_flag: str | None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class RawExtractedFinding(_StrictSchema):
    concept_raw: str
    status: Literal["present", "absent", "possible", "past", "conditional"]
    hedge_phrase: str | None
    negation_phrase: str | None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class RawExtractedRecommendation(_StrictSchema):
    text: str
    urgency: Literal["routine", "prompt", "urgent", "critical"]


class RawExtractedMedication(_StrictSchema):
    name: str
    dose_raw: str | None


class RawExtractionOutput(_StrictSchema):
    """Strict JSON Schema output returned by NVIDIA NIM structured extraction."""

    lab_results: list[RawExtractedLabRow]
    findings: list[RawExtractedFinding]
    impressions: list[str]
    recommendations: list[RawExtractedRecommendation]
    medications: list[RawExtractedMedication]
    extraction_warnings: list[str]


_EXTRACTOR_SYSTEM_PROMPT = (
    "You are a precise medical document information extractor for Medibrief AI. "
    "Extract every laboratory test row, clinical finding, impression, recommendation, and "
    "medication mention strictly matching the JSON schema.\n"
    "CRITICAL SAFETY RULES:\n"
    "1. NEVER invent missing values, missing units, missing flags, or missing reference ranges. "
    "If no reference range is printed for a test (e.g., blank cell), set ref_range_raw to null.\n"
    "2. Copy values and comparators faithfully (e.g., raw_value='<0.05', numeric_value=0.05, "
    "comparator='<'). Preserve printed sex/age-stratified reference ranges verbatim.\n"
    "3. Preserve exact uncertainty and negation wording in findings: e.g., 'cannot exclude "
    "early hepatic steatosis' MUST have status='possible' and hedge_phrase='cannot exclude'; "
    "'no evidence of Graves disease' MUST have status='absent' and "
    "negation_phrase='no evidence of'.\n"
    "4. Never diagnose conditions or add clinical advice not explicitly printed in the report.\n"
    "5. Return valid JSON only matching the schema."
)


class StructuredReportExtractor:
    """Extracts a draft ReportIR from a scrubbed document via NVIDIA NIM."""

    def __init__(
        self,
        router: LLMRouter,
        *,
        max_tokens: int = 4096,
        max_input_chars: int = 24000,
    ) -> None:
        self._router = router
        self._max_tokens = max_tokens
        self._max_input_chars = max_input_chars

    def extract_raw(
        self,
        doc: ScrubbedDocument | IngestedDocument,
        *,
        model_override: str | None = None,
    ) -> tuple[RawExtractionOutput, str]:
        """Call NVIDIA NIM (ModelRole.EXTRACTION) and return validated RawExtractionOutput."""
        ingested = doc.document if isinstance(doc, ScrubbedDocument) else doc
        data_class = doc.data_class

        prompt_text = self._format_document_for_extraction(ingested)
        request = LLMRequest(
            messages=[
                ChatMessage(role="system", content=_EXTRACTOR_SYSTEM_PROMPT),
                ChatMessage(role="user", content=prompt_text),
            ],
            role=ModelRole.EXTRACTION,
            data_class=data_class,
            contains_private_context=(
                data_class in {DataClass.PRIVATE_REAL, DataClass.CREDENTIALED}
            ),
            model_override=model_override,
            response_schema=RawExtractionOutput,
            temperature=0.0,
            max_tokens=self._max_tokens,
        )

        response = self._router.generate(request)
        if response.parsed_json is None:
            raise StructuredOutputError(
                f"NVIDIA NIM extractor ({response.model}) returned no parsed JSON payload.",
                provider=response.provider.value,
            )

        parsed = RawExtractionOutput.model_validate(response.parsed_json)
        return parsed, response.model

    def _format_document_for_extraction(self, ingested: IngestedDocument) -> str:
        """Render multi-page scrubbed text + structured tables cleanly for extraction."""
        sections: list[str] = []
        for page in ingested.pages:
            sections.append(f"--- PAGE {page.page_num} ---")
            if page.text.strip():
                sections.append(page.text.strip())
            for t_idx, tbl in enumerate(page.tables, start=1):
                if tbl.rows:
                    rows_txt = "\n".join(" | ".join(r) for r in tbl.rows)
                    sections.append(f"[TABLE {t_idx} PAGE {page.page_num}]\n{rows_txt}")
        combined = "\n\n".join(sections).strip() or ingested.full_text.strip()
        return combined[: self._max_input_chars]


class ReportExtractionPipeline:
    """End-to-end Milestone 2 pipeline: ScrubbedDocument -> Verified ReportIR.

    Combines NVIDIA NIM classification & structured extraction (SYNTHETIC/PUBLIC only)
    with local bbox provenance, local LOINC/alias mapping, local medspaCy ConText
    hedging/negation preservation, and local deterministic clinical rules.
    """

    def __init__(
        self,
        *,
        router: LLMRouter,
        classifier: DocumentClassifier | None = None,
        extractor: StructuredReportExtractor | None = None,
        rules_engine: DeterministicClinicalRulesEngine | None = None,
        context_analyzer: ClinicalContextAnalyzer | None = None,
    ) -> None:
        self._classifier = classifier or DocumentClassifier(router)
        self._extractor = extractor or StructuredReportExtractor(router)
        self._rules = rules_engine or DeterministicClinicalRulesEngine()
        self._context = context_analyzer or ClinicalContextAnalyzer()

    def build_report_ir(
        self,
        scrubbed: ScrubbedDocument,
        *,
        classification_model_override: str | None = None,
        extraction_model_override: str | None = None,
    ) -> ReportIR:
        """Produce a fully enriched, deterministically validated ReportIR."""
        ingested = scrubbed.document
        demographics = scrubbed.demographics
        # Preserve original fail-closed DataClass unconditionally.
        data_class = scrubbed.data_class

        cls_out: ClassificationOutcome = self._classifier.classify(
            scrubbed,
            model_override=classification_model_override,
        )

        # Short-circuit unreadable or non-medical documents cleanly without fabricating labs.
        if cls_out.report_type in {ReportType.UNREADABLE, ReportType.NON_MEDICAL} or (
            not cls_out.is_medical
        ):
            warnings = list(ingested.warnings)
            if cls_out.report_type is ReportType.NON_MEDICAL:
                warnings.append(
                    "Uploaded document was classified as non-medical; structured medical "
                    "extraction was skipped."
                )
            return ReportIR(
                document_id=ingested.document_id,
                data_class=data_class,
                report_type=cls_out.report_type,
                is_medical=cls_out.is_medical,
                ocr_engine_used=ingested.ocr_engine_used,
                ocr_quality_score=ingested.ocr_quality_score,
                patient_age_years=demographics.patient_age_years,
                patient_sex=demographics.patient_sex,
                warnings=warnings,
                classification_model=cls_out.model_used,
                extraction_model=None,
                classification_confidence=cls_out.confidence,
            )

        raw_out, extraction_model = self._extractor.extract_raw(
            scrubbed,
            model_override=extraction_model_override,
        )

        lab_results = [
            LabResult(
                test_name_raw=row.test_name_raw.strip(),
                raw_value=row.raw_value.strip(),
                numeric_value=row.numeric_value,
                comparator=Comparator(row.comparator) if row.comparator else None,
                unit_raw=row.unit_raw.strip() if row.unit_raw and row.unit_raw.strip() else None,
                ref_range_raw=(
                    row.ref_range_raw.strip()
                    if row.ref_range_raw and row.ref_range_raw.strip()
                    else None
                ),
                printed_flag=(
                    row.printed_flag.strip()
                    if row.printed_flag and row.printed_flag.strip()
                    else None
                ),
                confidence=row.confidence,
            )
            for row in raw_out.lab_results
            if row.test_name_raw.strip()
        ]

        findings = [
            ClinicalFinding(
                concept_raw=f.concept_raw.strip(),
                status=CertaintyStatus(f.status),
                hedge_phrase=(
                    f.hedge_phrase.strip()
                    if f.hedge_phrase and f.hedge_phrase.strip()
                    else None
                ),
                negation_phrase=(
                    f.negation_phrase.strip()
                    if f.negation_phrase and f.negation_phrase.strip()
                    else None
                ),
                confidence=f.confidence,
                context_engine="llm_only",
            )
            for f in raw_out.findings
            if f.concept_raw.strip()
        ]

        # Local medspaCy ConText cross-check preserving hedging & negation (SAFE-03).
        enriched_findings = self._context.enrich_findings(ingested.full_text, findings)

        recommendations = [
            Recommendation(text=r.text.strip(), urgency=UrgencyLevel(r.urgency))
            for r in raw_out.recommendations
            if r.text.strip()
        ]
        medications = [
            MedicationMention(
                name=m.name.strip(),
                dose_raw=m.dose_raw.strip() if m.dose_raw and m.dose_raw.strip() else None,
            )
            for m in raw_out.medications
            if m.name.strip()
        ]

        cleaned_ext_warnings = [w.strip() for w in raw_out.extraction_warnings if w.strip()]
        merged_warnings = list(dict.fromkeys([*ingested.warnings, *cleaned_ext_warnings]))

        draft_ir = ReportIR(
            document_id=ingested.document_id,
            data_class=data_class,
            report_type=cls_out.report_type,
            is_medical=cls_out.is_medical,
            ocr_engine_used=ingested.ocr_engine_used,
            ocr_quality_score=ingested.ocr_quality_score,
            patient_age_years=demographics.patient_age_years,
            patient_sex=demographics.patient_sex,
            lab_results=lab_results,
            findings=enriched_findings,
            impressions=[imp.strip() for imp in raw_out.impressions if imp.strip()],
            recommendations=recommendations,
            medications=medications,
            warnings=merged_warnings,
            classification_model=cls_out.model_used,
            extraction_model=extraction_model,
            classification_confidence=cls_out.confidence,
        )

        # Attach page numbers & normalized bounding boxes from IngestedDocument.
        grounded_ir = attach_report_provenance(draft_ir, ingested)

        # Apply deterministic local LOINC normalization, printed-range math, critical values,
        # OCR flag cross-check, and SafetyFlags computation.
        return self._rules.evaluate_report(grounded_ir)
