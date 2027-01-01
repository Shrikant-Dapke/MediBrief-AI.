"""NVIDIA NIM document classification (ModelRole.CLASSIFICATION, SYNTHETIC/PUBLIC only).

Uses the explicitly configured NVIDIA_CLASSIFICATION_MODEL (approved: Nemotron 3 Ultra)
via LLMRouter with OpenAI strict JSON Schema mode. Unreadable documents short-circuit
locally with 0 LLM calls. PRIVATE_REAL and CREDENTIALED documents are hard-blocked at
both router (Gate 1) and provider (Gate 2) boundaries with 0 outbound network requests.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from medibrief.extract.schemas import ReportType
from medibrief.ingest.schemas import IngestedDocument
from medibrief.llm.exceptions import StructuredOutputError
from medibrief.llm.router import LLMRouter
from medibrief.llm.types import ChatMessage, LLMRequest, ModelRole
from medibrief.privacy.data_class import DataClass
from medibrief.privacy.presidio_filter import ScrubbedDocument


class DocumentClassificationOutput(BaseModel):
    """Strict JSON Schema output returned by NVIDIA NIM document classification."""

    model_config = ConfigDict(extra="forbid")

    report_type: Literal[
        "lab_report",
        "radiology",
        "pathology",
        "discharge_summary",
        "clinical_note",
        "mixed",
        "non_medical",
    ]
    is_medical: bool
    has_lab_table: bool
    has_narrative_findings: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class ClassificationOutcome(BaseModel):
    """Verified document classification outcome with model provenance."""

    report_type: ReportType
    is_medical: bool
    has_lab_table: bool
    has_narrative_findings: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    model_used: str | None = None


_CLASSIFIER_SYSTEM_PROMPT = (
    "You are a medical document type classifier for an educational research assistant. "
    "Classify the uploaded document strictly according to the provided JSON schema.\n"
    "Rules:\n"
    "- Use 'lab_report' for blood/urine/biochemistry/hematology/thyroid/pathology-lab "
    "result panels even if they include a brief laboratory comment or impression.\n"
    "- Use 'radiology' for X-ray, CT, MRI, ultrasound, or imaging reports.\n"
    "- Use 'pathology' for biopsy, cytology, or histopathology reports.\n"
    "- Use 'discharge_summary' ONLY for hospital inpatient discharge summaries.\n"
    "- Use 'clinical_note' for outpatient/progress/consultation notes.\n"
    "- Use 'mixed' when multiple major report categories appear together.\n"
    "- Use 'non_medical' when the document is not a clinical/medical report.\n"
    "- Return valid JSON only matching the schema exactly."
)


class DocumentClassifier:
    """Classifies scrubbed documents via NVIDIA NIM (ModelRole.CLASSIFICATION)."""

    def __init__(
        self,
        router: LLMRouter,
        *,
        max_tokens: int = 1024,
        max_input_chars: int = 6000,
    ) -> None:
        self._router = router
        self._max_tokens = max_tokens
        self._max_input_chars = max_input_chars

    def classify(
        self,
        doc: ScrubbedDocument | IngestedDocument,
        *,
        model_override: str | None = None,
    ) -> ClassificationOutcome:
        """Classify a scrubbed document into a canonical ReportType.

        - Unreadable documents short-circuit locally as ReportType.UNREADABLE (0 LLM calls).
        - PRIVATE_REAL / CREDENTIALED documents raise PrivacyViolationError with 0 HTTP calls.
        """
        ingested = doc.document if isinstance(doc, ScrubbedDocument) else doc
        data_class = doc.data_class

        if not ingested.is_readable or not ingested.full_text.strip():
            return ClassificationOutcome(
                report_type=ReportType.UNREADABLE,
                is_medical=False,
                has_lab_table=False,
                has_narrative_findings=False,
                confidence=1.0,
                rationale="Document failed local readability/OCR quality threshold.",
                model_used=None,
            )

        excerpt = ingested.full_text.strip()[: self._max_input_chars]
        request = LLMRequest(
            messages=[
                ChatMessage(role="system", content=_CLASSIFIER_SYSTEM_PROMPT),
                ChatMessage(role="user", content=excerpt),
            ],
            role=ModelRole.CLASSIFICATION,
            data_class=data_class,
            contains_private_context=(
                data_class in {DataClass.PRIVATE_REAL, DataClass.CREDENTIALED}
            ),
            model_override=model_override,
            response_schema=DocumentClassificationOutput,
            temperature=0.0,
            max_tokens=self._max_tokens,
        )

        response = self._router.generate(request)
        if response.parsed_json is None:
            raise StructuredOutputError(
                f"NVIDIA NIM classifier ({response.model}) returned no parsed JSON payload.",
                provider=response.provider.value,
            )

        parsed = DocumentClassificationOutput.model_validate(response.parsed_json)
        return ClassificationOutcome(
            report_type=ReportType(parsed.report_type),
            is_medical=parsed.is_medical,
            has_lab_table=parsed.has_lab_table,
            has_narrative_findings=parsed.has_narrative_findings,
            confidence=parsed.confidence,
            rationale=parsed.rationale,
            model_used=response.model,
        )
