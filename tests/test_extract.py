"""Unit & integration tests for Milestone 2 NVIDIA NIM extraction, provenance, errors & privacy."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from eval.synthetic_gen import (
    build_synthetic_indian_report,
    build_synthetic_us_report,
    render_blank_unreadable_image_bytes,
    render_native_pdf_bytes,
)
from medibrief.config import MedibriefSettings
from medibrief.extract.classifier import DocumentClassifier
from medibrief.extract.extractor import ReportExtractionPipeline, StructuredReportExtractor
from medibrief.extract.schemas import CertaintyStatus, LabFlag, ReportType
from medibrief.ingest.pdf_native import NativePdfEngine
from medibrief.ingest.pipeline import DocumentIngestionPipeline
from medibrief.ingest.schemas import IngestedDocument, OCREngine
from medibrief.llm.exceptions import (
    ProviderAuthError,
    ProviderConfigurationError,
    ProviderRateLimitError,
    StructuredOutputError,
)
from medibrief.llm.providers.nvidia_nim import NvidiaNimProvider
from medibrief.llm.router import LLMRouter
from medibrief.llm.types import ModelRole
from medibrief.privacy.data_class import DataClass, PrivacyViolationError
from medibrief.privacy.presidio_filter import MedicalPresidioScrubber, ScrubbedDocument

APPROVED_CLASSIFIER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
APPROVED_EXTRACTOR_MODEL = "poolside/laguna-xs-2.1"


@pytest.fixture(scope="module")
def scrubber() -> MedicalPresidioScrubber:
    return MedicalPresidioScrubber()


def _build_m2_router(
    handler: Any,
    *,
    classification_model: str | None = APPROVED_CLASSIFIER_MODEL,
    extraction_model: str | None = APPROVED_EXTRACTOR_MODEL,
) -> tuple[LLMRouter, list[dict[str, Any]]]:
    captured: list[dict[str, Any]] = []

    def wrapped(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured.append(body)
        return handler(req, body)

    settings = MedibriefSettings(
        _env_file=None,  # type: ignore[call-arg]
        nvidia_api_key=SecretStr("nvapi-M2UnitTestKey123456"),
        nvidia_classification_model=classification_model,
        nvidia_extraction_model=extraction_model,
        nvidia_planning_model="nvidia/nemotron-3-ultra-550b-a55b",
        nvidia_writer_model="nvidia/nemotron-3-ultra-550b-a55b",
        nvidia_judge_model=None,
    )
    provider = NvidiaNimProvider(
        api_key=settings.nvidia_api_key,
        role_models={
            ModelRole.CLASSIFICATION: settings.nvidia_model_for_role("classification"),
            ModelRole.EXTRACTION: settings.nvidia_model_for_role("extraction"),
            ModelRole.PLANNING: settings.nvidia_model_for_role("planning"),
            ModelRole.WRITER: settings.nvidia_model_for_role("writer"),
            ModelRole.JUDGE: settings.nvidia_model_for_role("judge"),
        },
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(wrapped)),
        sleep_fn=lambda _s: None,
    )
    return LLMRouter(settings=settings, nvidia_provider=provider, cache=None), captured


def _nim_json_response(model: str, payload: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(payload),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
        },
    )


def test_full_m2_pipeline_end_to_end_with_bbox_provenance_loinc_context_and_rules(
    scrubber: MedicalPresidioScrubber,
) -> None:
    spec = build_synthetic_indian_report(seed=201)
    pdf_bytes = render_native_pdf_bytes(spec)

    ingest_pipe = DocumentIngestionPipeline(
        native_engine=NativePdfEngine(),
        enable_paddle_fallback=False,
    )
    ingested = ingest_pipe.ingest_bytes(
        pdf_bytes, "syn_in_201.pdf", data_class=DataClass.SYNTHETIC
    )
    scrubbed = scrubber.scrub_document(ingested)

    def handler(_req: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        assert "guided_json" not in body
        assert body["response_format"]["type"] == "json_schema"
        schema_name = body["response_format"]["json_schema"]["name"]
        if schema_name.lower() == "documentclassificationoutput":
            assert body["model"] == APPROVED_CLASSIFIER_MODEL
            return _nim_json_response(
                APPROVED_CLASSIFIER_MODEL,
                {
                    "report_type": "lab_report",
                    "is_medical": True,
                    "has_lab_table": True,
                    "has_narrative_findings": True,
                    "confidence": 0.98,
                    "rationale": "Synthetic biochemistry and hematology panel with lab comment.",
                },
            )
        assert body["model"] == APPROVED_EXTRACTOR_MODEL
        return _nim_json_response(
            APPROVED_EXTRACTOR_MODEL,
            {
                "lab_results": [
                    {
                        "test_name_raw": "SGPT (ALT)",
                        "raw_value": "84",
                        "numeric_value": 84.0,
                        "comparator": None,
                        "unit_raw": "U/L",
                        "ref_range_raw": "7 - 56",
                        "printed_flag": "H",
                        "confidence": 0.99,
                    },
                    {
                        "test_name_raw": "Serum Potassium",
                        "raw_value": "6.4",
                        "numeric_value": 6.4,
                        "comparator": None,
                        "unit_raw": "mmol/L",
                        "ref_range_raw": "3.5 - 5.1",
                        "printed_flag": "HH",
                        "confidence": 0.99,
                    },
                    {
                        "test_name_raw": "Hemoglobin",
                        "raw_value": "11.1",
                        "numeric_value": 11.1,
                        "comparator": None,
                        "unit_raw": "g/dL",
                        "ref_range_raw": "M: 13.5 - 17.5, F: 12.0 - 15.5",
                        "printed_flag": "L",
                        "confidence": 0.99,
                    },
                    {
                        "test_name_raw": "TSH (Ultra-sensitive)",
                        "raw_value": "<0.05",
                        "numeric_value": 0.05,
                        "comparator": "<",
                        "unit_raw": "mIU/L",
                        "ref_range_raw": "0.40 - 4.00",
                        "printed_flag": "L",
                        "confidence": 0.99,
                    },
                    {
                        "test_name_raw": "Vitamin B12",
                        "raw_value": "310",
                        "numeric_value": 310.0,
                        "comparator": None,
                        "unit_raw": "pg/mL",
                        "ref_range_raw": None,
                        "printed_flag": None,
                        "confidence": 0.99,
                    },
                    {
                        "test_name_raw": "Sr. Creatinine",
                        "raw_value": "0.92",
                        "numeric_value": 0.92,
                        "comparator": None,
                        "unit_raw": "mg/dL",
                        "ref_range_raw": "0.70 - 1.30",
                        "printed_flag": "H",  # Deliberate OCR mismatch!
                        "confidence": 0.95,
                    },
                ],
                "findings": [
                    {
                        # Deliberately overconfident LLM status: medspaCy MUST override to POSSIBLE
                        "concept_raw": "early hepatic steatosis",
                        "status": "present",
                        "hedge_phrase": None,
                        "negation_phrase": None,
                        "confidence": 0.92,
                    }
                ],
                "impressions": [
                    "Mildly elevated SGPT and SGOT; cannot exclude early hepatic steatosis."
                ],
                "recommendations": [
                    {
                        "text": "Clinical correlation and repeat LFT recommended.",
                        "urgency": "routine",
                    }
                ],
                "medications": [],
                "extraction_warnings": [],
            },
        )

    router, calls = _build_m2_router(handler)
    m2_pipe = ReportExtractionPipeline(router=router)
    report_ir = m2_pipe.build_report_ir(scrubbed)
    router.close()

    assert len(calls) == 2
    assert report_ir.data_class is DataClass.SYNTHETIC
    assert report_ir.report_type is ReportType.LAB_REPORT
    assert report_ir.classification_model == APPROVED_CLASSIFIER_MODEL
    assert report_ir.extraction_model == APPROVED_EXTRACTOR_MODEL
    assert report_ir.ocr_engine_used is OCREngine.PYPDFIUM2
    assert report_ir.patient_sex == spec.pii.sex
    assert report_ir.patient_age_years == spec.pii.age_years

    by_loinc = {lab.loinc_code: lab for lab in report_ir.lab_results}
    assert by_loinc["1742-6"].computed_flag is LabFlag.HIGH
    assert by_loinc["2823-3"].computed_flag is LabFlag.CRITICAL_HIGH
    assert by_loinc["2823-3"].is_critical is True
    assert by_loinc["718-7"].computed_flag is LabFlag.LOW
    assert by_loinc["3016-3"].computed_flag is LabFlag.LOW
    assert by_loinc["2132-9"].computed_flag is LabFlag.NO_REFERENCE_RANGE
    assert by_loinc["2132-9"].ref_range_raw is None
    assert by_loinc["2160-0"].computed_flag is LabFlag.NORMAL
    assert by_loinc["2160-0"].ocr_mismatch_warning is True

    # Verify normalized BBox provenance attached to every extracted lab row and finding!
    for lab in report_ir.lab_results:
        assert lab.source_span is not None
        assert lab.source_span.page_num == 1
        assert lab.source_span.bbox is not None
        assert 0.0 <= lab.source_span.bbox.x0 <= lab.source_span.bbox.x1 <= 1.0
        assert 0.0 <= lab.source_span.bbox.y0 <= lab.source_span.bbox.y1 <= 1.0

    assert len(report_ir.findings) == 1
    finding = report_ir.findings[0]
    assert finding.status is CertaintyStatus.POSSIBLE
    assert finding.hedge_phrase is not None and "cannot exclude" in finding.hedge_phrase.lower()
    assert finding.context_engine == "medspacy_context"
    assert finding.source_span is not None and finding.source_span.page_num == 1

    assert report_ir.safety_flags.has_critical_values is True
    assert report_ir.safety_flags.has_ocr_mismatch is True
    assert report_ir.safety_flags.has_missing_reference_ranges is True
    assert report_ir.safety_flags.has_hedged_findings is True


@pytest.mark.parametrize("blocked_class", [DataClass.PRIVATE_REAL, DataClass.CREDENTIALED])
def test_m2_classifier_extractor_and_pipeline_hard_block_private_and_credentialed(
    scrubber: MedicalPresidioScrubber,
    blocked_class: DataClass,
) -> None:
    spec = build_synthetic_us_report(seed=105)
    pdf_bytes = render_native_pdf_bytes(spec)
    ingest_pipe = DocumentIngestionPipeline(
        native_engine=NativePdfEngine(),
        enable_paddle_fallback=False,
    )
    ingested = ingest_pipe.ingest_bytes(pdf_bytes, "private.pdf", data_class=blocked_class)
    scrubbed = scrubber.scrub_document(ingested)

    router, calls = _build_m2_router(lambda _r, _b: httpx.Response(500))
    classifier = DocumentClassifier(router)
    extractor = StructuredReportExtractor(router)
    m2_pipe = ReportExtractionPipeline(router=router, classifier=classifier, extractor=extractor)

    with pytest.raises(PrivacyViolationError):
        classifier.classify(scrubbed)
    with pytest.raises(PrivacyViolationError):
        extractor.extract_raw(scrubbed)
    with pytest.raises(PrivacyViolationError):
        m2_pipe.build_report_ir(scrubbed)

    # Zero outbound HTTP calls to NVIDIA NIM even after local Presidio scrubbing!
    assert calls == []
    router.close()


def test_unreadable_and_non_medical_documents_skip_extraction_cleanly() -> None:
    # Unreadable document short-circuits locally with 0 LLM calls.
    unreadable_doc = IngestedDocument(
        document_id="doc-blank",
        filename_sanitized="blank.png",
        mime_type="image/png",
        sha256_hash="0" * 64,
        file_size_bytes=len(render_blank_unreadable_image_bytes()),
        page_count=1,
        data_class=DataClass.SYNTHETIC,
        ocr_engine_used=OCREngine.DOCLING,
        ocr_quality_score=0.0,
        is_readable=False,
        full_text="",
        warnings=["Blank image"],
    )
    scrubbed_unreadable = ScrubbedDocument(
        document=unreadable_doc,
        data_class=DataClass.SYNTHETIC,
    )
    router_u, calls_u = _build_m2_router(lambda _r, _b: httpx.Response(500))
    ir_u = ReportExtractionPipeline(router=router_u).build_report_ir(scrubbed_unreadable)
    assert calls_u == []
    assert ir_u.report_type is ReportType.UNREADABLE
    assert ir_u.is_medical is False
    assert ir_u.lab_results == []
    router_u.close()

    # Non-medical document stops after classification without calling extractor.
    non_med_doc = IngestedDocument(
        document_id="doc-invoice",
        filename_sanitized="invoice.pdf",
        mime_type="application/pdf",
        sha256_hash="1" * 64,
        file_size_bytes=512,
        page_count=1,
        data_class=DataClass.SYNTHETIC,
        ocr_engine_used=OCREngine.PYPDFIUM2,
        ocr_quality_score=0.95,
        is_readable=True,
        full_text="INVOICE #4401: Office Supplies Total $45.00 Due Upon Receipt.",
    )
    scrubbed_nm = ScrubbedDocument(document=non_med_doc, data_class=DataClass.SYNTHETIC)
    router_nm, calls_nm = _build_m2_router(
        lambda _r, _b: _nim_json_response(
            APPROVED_CLASSIFIER_MODEL,
            {
                "report_type": "non_medical",
                "is_medical": False,
                "has_lab_table": False,
                "has_narrative_findings": False,
                "confidence": 0.99,
                "rationale": "Commercial office supplies invoice.",
            },
        )
    )
    ir_nm = ReportExtractionPipeline(router=router_nm).build_report_ir(scrubbed_nm)
    assert len(calls_nm) == 1
    assert ir_nm.report_type is ReportType.NON_MEDICAL
    assert ir_nm.is_medical is False
    assert ir_nm.extraction_model is None
    assert ir_nm.lab_results == []
    router_nm.close()


def test_extraction_errors_and_missing_role_models_fail_cleanly_without_fallback() -> None:
    doc = IngestedDocument(
        document_id="doc-err",
        filename_sanitized="syn.pdf",
        mime_type="application/pdf",
        sha256_hash="2" * 64,
        file_size_bytes=256,
        page_count=1,
        data_class=DataClass.SYNTHETIC,
        ocr_engine_used=OCREngine.PYPDFIUM2,
        ocr_quality_score=0.95,
        is_readable=True,
        full_text="SGPT (ALT) 84 U/L Range 7 - 56 H",
    )
    scrubbed = ScrubbedDocument(document=doc, data_class=DataClass.SYNTHETIC)

    # 1. Invalid JSON from extractor raises StructuredOutputError.
    router_bad_json, _ = _build_m2_router(
        lambda _r, _b: httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "{not valid json"}}]},
        )
    )
    with pytest.raises(StructuredOutputError):
        StructuredReportExtractor(router_bad_json).extract_raw(scrubbed)
    router_bad_json.close()

    # 2. HTTP 429 rate-limit propagates without silent fallback.
    router_429, _ = _build_m2_router(
        lambda _r, _b: httpx.Response(429, headers={"Retry-After": "60"}, text="rate limited")
    )
    with pytest.raises(ProviderRateLimitError):
        DocumentClassifier(router_429).classify(scrubbed)
    router_429.close()

    # 3. HTTP 401 auth error propagates cleanly.
    router_401, _ = _build_m2_router(lambda _r, _b: httpx.Response(401, text="bad key"))
    with pytest.raises(ProviderAuthError):
        StructuredReportExtractor(router_401).extract_raw(scrubbed)
    router_401.close()

    # 4. Unset NVIDIA_CLASSIFICATION_MODEL must NEVER silently fall back to extraction model!
    router_unassigned, calls_unassigned = _build_m2_router(
        lambda _r, _b: httpx.Response(500),
        classification_model=None,
        extraction_model=APPROVED_EXTRACTOR_MODEL,
    )
    with pytest.raises(ProviderConfigurationError):
        DocumentClassifier(router_unassigned).classify(scrubbed)
    assert calls_unassigned == []
    router_unassigned.close()
