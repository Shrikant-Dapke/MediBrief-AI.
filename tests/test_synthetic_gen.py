"""Unit tests for the synthetic US and Indian medical/lab report generator."""

from __future__ import annotations

import json
from pathlib import Path

from eval.synthetic_gen import (
    build_allowlist_50_benchmark_text,
    build_synthetic_indian_report,
    build_synthetic_us_report,
    generate_synthetic_corpus,
    render_blank_unreadable_image_bytes,
    render_degraded_scan_bytes,
    render_native_pdf_bytes,
    render_report_plain_text,
)
from medibrief.ingest.validation import detect_mime_from_magic_bytes
from medibrief.privacy.data_class import DataClass
from medibrief.privacy.presidio_filter import MEDICAL_ALLOWLIST_50


def test_us_and_indian_synthetic_specs_cover_clinical_and_pii_ground_truth() -> None:
    us = build_synthetic_us_report(seed=101)
    india = build_synthetic_indian_report(seed=201)

    assert us.data_class is DataClass.SYNTHETIC
    assert india.data_class is DataClass.SYNTHETIC
    assert us.locale == "US"
    assert india.locale == "IN"

    # Both must include a deliberately missing Vitamin B12 printed range (SAFE-02)
    # and a critical Potassium threshold (SAFE-05).
    for spec in (us, india):
        b12_rows = [r for r in spec.lab_rows if "b12" in r.test_name.lower()]
        assert len(b12_rows) == 1
        assert b12_rows[0].ref_range == ""

        crit_rows = [r for r in spec.lab_rows if r.is_critical]
        assert len(crit_rows) >= 1
        assert any("cannot exclude" in c.lower() for c in spec.clinical_comments)

    assert "US_SSN" in us.pii.national_ids
    assert {"IN_AADHAAR", "IN_PAN", "IN_ABHA"}.issubset(india.pii.national_ids.keys())

    us_text = render_report_plain_text(us)
    in_text = render_report_plain_text(india)
    assert "Alanine Aminotransferase" in us_text
    assert "SGPT (ALT)" in in_text


def test_render_native_pdf_degraded_scans_and_unreadable_fixtures() -> None:
    spec = build_synthetic_indian_report(seed=205)
    native_pdf = render_native_pdf_bytes(spec)
    assert detect_mime_from_magic_bytes(native_pdf) == "application/pdf"

    scan_pdf = render_degraded_scan_bytes(native_pdf, output_format="pdf")
    scan_png = render_degraded_scan_bytes(native_pdf, output_format="png")
    scan_jpg = render_degraded_scan_bytes(native_pdf, output_format="jpeg")
    blank_png = render_blank_unreadable_image_bytes()

    assert detect_mime_from_magic_bytes(scan_pdf) == "application/pdf"
    assert detect_mime_from_magic_bytes(scan_png) == "image/png"
    assert detect_mime_from_magic_bytes(scan_jpg) == "image/jpeg"
    assert detect_mime_from_magic_bytes(blank_png) == "image/png"


def test_generate_synthetic_corpus_writes_manifest_and_artifacts(tmp_path: Path) -> None:
    manifest = generate_synthetic_corpus(tmp_path, pairs=1)
    assert len(manifest) == 2
    assert {item["locale"] for item in manifest} == {"US", "IN"}

    manifest_file = tmp_path / "manifest.json"
    assert manifest_file.exists()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert len(loaded) == 2

    for item in loaded:
        assert item["data_class"] == DataClass.SYNTHETIC.value
        assert (tmp_path / item["native_pdf"]).exists()
        assert (tmp_path / item["scan_pdf"]).exists()
        assert (tmp_path / item["scan_png"]).exists()
        assert (tmp_path / item["ground_truth"]).exists()


def test_allowlist_50_benchmark_fixture_contains_all_50_terms() -> None:
    text, pii_literals, terms = build_allowlist_50_benchmark_text()
    assert len(terms) == 50
    assert terms == MEDICAL_ALLOWLIST_50
    assert len(pii_literals) >= 10
    for term in terms:
        assert term in text
