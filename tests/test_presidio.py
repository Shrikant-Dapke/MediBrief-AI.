"""Unit and integration tests for local Medical-Allowlist Presidio PII scrubbing (QG-1)."""

from __future__ import annotations

import httpx
import pytest
from pydantic import SecretStr

from eval.synthetic_gen import (
    build_allowlist_50_benchmark_text,
    build_synthetic_indian_report,
    build_synthetic_us_report,
    render_native_pdf_bytes,
    render_report_plain_text,
)
from medibrief.config import MedibriefSettings
from medibrief.ingest.pdf_native import NativePdfEngine
from medibrief.ingest.pipeline import DocumentIngestionPipeline
from medibrief.ingest.schemas import ExtractedTable, TableCell
from medibrief.llm.providers.nvidia_nim import NvidiaNimProvider
from medibrief.llm.router import LLMRouter
from medibrief.llm.types import ChatMessage, LLMRequest, ModelRole
from medibrief.privacy.data_class import DataClass, PrivacyViolationError
from medibrief.privacy.presidio_filter import (
    MEDICAL_ALLOWLIST_50,
    MedicalPresidioScrubber,
    extract_safe_demographics,
)


@pytest.fixture(scope="module")
def scrubber() -> MedicalPresidioScrubber:
    return MedicalPresidioScrubber()


def test_50_term_medical_allowlist_zero_false_redactions_and_100_percent_pii_recall(
    scrubber: MedicalPresidioScrubber,
) -> None:
    text, pii_literals, allowlist_50 = build_allowlist_50_benchmark_text()
    assert len(allowlist_50) == 50
    assert allowlist_50 == MEDICAL_ALLOWLIST_50

    result = scrubber.scrub_text(text)
    scrubbed_lower = result.scrubbed_text.lower()

    # QG-1: 100% synthetic PII recall across Indian + US identifiers.
    leaked_pii = [item for item in pii_literals if item.lower() in scrubbed_lower]
    assert leaked_pii == [], f"PII leaked after scrubbing: {leaked_pii}"

    # QG-1: 0 false redactions across all 50 canonical medical allowlist terms.
    lost_terms = [term for term in allowlist_50 if term.lower() not in scrubbed_lower]
    assert lost_terms == [], f"Medical allowlist terms falsely redacted: {lost_terms}"

    # Safe non-identifying demographics extracted while DOB is scrubbed.
    assert result.demographics.patient_age_years == 45
    assert result.demographics.patient_sex == "F"
    assert result.total_redactions >= len(pii_literals)


@pytest.mark.parametrize(
    "builder",
    [build_synthetic_us_report, build_synthetic_indian_report],
)
def test_us_and_indian_reports_redact_all_pii_and_preserve_clinical_values(
    scrubber: MedicalPresidioScrubber,
    builder: object,
) -> None:
    spec = builder()  # type: ignore[operator]
    raw_text = render_report_plain_text(spec)
    res = scrubber.scrub_text(raw_text)
    scrubbed_lower = res.scrubbed_text.lower()

    leaked = [s for s in spec.pii.all_sensitive_strings() if s.lower() in scrubbed_lower]
    assert leaked == [], f"Leaked PII in {spec.report_id}: {leaked}"

    lost_med = [t for t in spec.protected_medical_terms if t.lower() not in scrubbed_lower]
    assert lost_med == [], f"Protected terms lost in {spec.report_id}: {lost_med}"

    # Clinical values, comparators, and printed reference ranges remain intact.
    for row in spec.lab_rows:
        assert row.value.lower() in scrubbed_lower
        if row.ref_range:
            assert row.ref_range.lower() in scrubbed_lower

    assert res.demographics.patient_age_years == spec.pii.age_years
    assert res.demographics.patient_sex == spec.pii.sex


def test_safe_demographic_extraction_handles_common_us_and_indian_formats() -> None:
    d1 = extract_safe_demographics("Patient: [PATIENT_NAME] | Age: 54 Years | Sex: F")
    assert d1.patient_age_years == 54
    assert d1.patient_sex == "F"

    d2 = extract_safe_demographics("Age/Sex: 39 Yrs / Male | UHID: 12345")
    assert d2.patient_age_years == 39
    assert d2.patient_sex == "M"

    d3 = extract_safe_demographics("42Y/F Routine Biochemistry Panel")
    assert d3.patient_age_years == 42
    assert d3.patient_sex == "F"


@pytest.mark.parametrize("strict_class", [DataClass.PRIVATE_REAL, DataClass.CREDENTIALED])
def test_presidio_scrubbing_never_downgrades_data_class_and_router_still_blocks_cloud(
    scrubber: MedicalPresidioScrubber,
    strict_class: DataClass,
) -> None:
    spec = build_synthetic_indian_report(seed=209)
    pdf_bytes = render_native_pdf_bytes(spec)

    pipe = DocumentIngestionPipeline(
        native_engine=NativePdfEngine(),
        enable_paddle_fallback=False,
    )
    ingested = pipe.ingest_bytes(pdf_bytes, "patient_report.pdf", data_class=strict_class)
    # Attach a table containing PII to ensure table cells are also scrubbed.
    ingested.pages[0].tables.append(
        ExtractedTable(
            page_num=1,
            num_rows=1,
            num_cols=2,
            headers=["Field", "Value"],
            rows=[["Patient Name", f"Patient Name: {spec.pii.patient_name}"]],
            cells=[
                TableCell(row_idx=0, col_idx=0, text="Field", is_header=True),
                TableCell(
                    row_idx=0,
                    col_idx=1,
                    text=f"Patient Name: {spec.pii.patient_name}",
                ),
            ],
        )
    )

    scrubbed = scrubber.scrub_document(ingested)

    # Privacy invariant: automated PII scrubbing NEVER downgrades PRIVATE_REAL or CREDENTIALED.
    assert scrubbed.data_class is strict_class
    assert scrubbed.document.data_class is strict_class

    # Verify PII removed across full_text, page blocks, AND table cells.
    assert spec.pii.patient_name.lower() not in scrubbed.document.full_text.lower()
    for blk in scrubbed.document.pages[0].blocks:
        assert spec.pii.patient_name.lower() not in blk.text.lower()
    for cell in scrubbed.document.pages[0].tables[0].cells:
        assert spec.pii.patient_name.lower() not in cell.text.lower()

    # Verify zero outbound HTTP calls to NVIDIA NIM even AFTER local Presidio PII scrubbing.
    http_calls = 0

    def counting_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(200, json={})

    settings = MedibriefSettings(
        _env_file=None,  # type: ignore[call-arg]
        nvidia_api_key=SecretStr("nvapi-PrivateBlockCheck123"),
        nvidia_writer_model="nvidia/nemotron-3-ultra-550b-a55b",
    )
    provider = NvidiaNimProvider(
        api_key=settings.nvidia_api_key,
        role_models={ModelRole.WRITER: settings.nvidia_writer_model},
        http_client=httpx.Client(transport=httpx.MockTransport(counting_handler)),
        sleep_fn=lambda _s: None,
    )
    router = LLMRouter(settings=settings, nvidia_provider=provider, cache=None)
    with pytest.raises(PrivacyViolationError):
        router.generate(
            LLMRequest(
                messages=[ChatMessage(role="user", content=scrubbed.document.full_text)],
                data_class=scrubbed.data_class,
                role=ModelRole.WRITER,
            )
        )
    assert http_calls == 0
    router.close()
