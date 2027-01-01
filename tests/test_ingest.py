"""Unit and integration tests for Medibrief AI's two-tier local PDF & OCR ingestion layer."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from eval.synthetic_gen import (
    build_synthetic_indian_report,
    build_synthetic_us_report,
    render_blank_unreadable_image_bytes,
    render_degraded_scan_bytes,
    render_native_pdf_bytes,
)
from medibrief.ingest.docling_engine import DoclingOcrEngine
from medibrief.ingest.paddle_engine import PaddleOcrEngine
from medibrief.ingest.pdf_native import NativePdfEngine
from medibrief.ingest.pipeline import DocumentIngestionPipeline
from medibrief.ingest.quality import score_page_quality
from medibrief.ingest.schemas import (
    BBox,
    BlockType,
    FileTooLargeError,
    FileValidationError,
    IngestedPage,
    OCREngine,
    OCREngineError,
    PageLimitExceededError,
    TextBlock,
    UnsupportedFileTypeError,
    UploadNotAllowedError,
)
from medibrief.ingest.validation import (
    detect_mime_from_magic_bytes,
    ephemeral_upload_file,
    sanitize_filename,
    validate_upload_bytes,
)
from medibrief.privacy.data_class import DataClass


def _token_match_rate(text: str, expected_tokens: list[str]) -> float:
    norm = " ".join(text.lower().split())
    hits = sum(1 for tok in expected_tokens if tok.lower() in norm)
    return 100.0 * hits / max(len(expected_tokens), 1)


def _make_multipage_pdf(page_count: int) -> bytes:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for i in range(page_count):
        c.drawString(72, 720, f"Synthetic Lab Page {i + 1}: Hemoglobin 13.5 g/dL Normal.")
        c.showPage()
    c.save()
    return buf.getvalue()


class _StubDocling:
    def __init__(
        self,
        pages: list[IngestedPage] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.pages = pages or []
        self.error = error
        self.calls = 0

    def parse(self, file_path: Path) -> list[IngestedPage]:
        self.calls += 1
        assert file_path.exists()
        if self.error is not None:
            raise self.error
        return self.pages


class _StubPaddle:
    def __init__(
        self,
        pages: list[IngestedPage] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.pages = pages or []
        self.error = error
        self.calls = 0

    def parse(self, file_path: Path, *, mime_type: str) -> list[IngestedPage]:
        self.calls += 1
        assert file_path.exists()
        if self.error is not None:
            raise self.error
        return self.pages


def _make_page(text: str, *, engine: OCREngine, quality: float) -> IngestedPage:
    return IngestedPage(
        page_num=1,
        width=800.0,
        height=1000.0,
        text=text,
        blocks=[
            TextBlock(
                text=text,
                page_num=1,
                bbox=BBox(x0=0.05, y0=0.05, x1=0.95, y1=0.25),
                block_type=BlockType.TEXT,
                confidence=quality,
            )
        ],
        tables=[],
        char_count=len(text.strip()),
        engine_used=engine,
        quality_score=quality,
        mean_confidence=quality,
    )


def test_validation_rejects_empty_oversized_spoofed_and_unsupported_files() -> None:
    with pytest.raises(FileValidationError):
        validate_upload_bytes(b"", "empty.pdf")

    with pytest.raises(FileTooLargeError):
        validate_upload_bytes(b"%PDF-1.7\n" + b"0" * 1024, "huge.pdf", max_size_bytes=512)

    with pytest.raises(UnsupportedFileTypeError):
        validate_upload_bytes(b"Not a real PDF file", "fake.pdf")

    # Valid PNG bytes claiming application/pdf must be rejected.
    png_bytes = render_blank_unreadable_image_bytes()
    with pytest.raises(UnsupportedFileTypeError):
        validate_upload_bytes(png_bytes, "mismatch.pdf", claimed_mime="application/pdf")

    assert detect_mime_from_magic_bytes(b"RIFF\x00\x00\x00\x00WEBP1234") == "image/webp"
    assert sanitize_filename("../../secret/my report (1).pdf") == "my_report_1_.pdf"


def test_validation_enforces_fail_closed_default_and_hf_demo_upload_lockout() -> None:
    pdf_bytes = _make_multipage_pdf(1)

    # Default upload classification is fail-closed PRIVATE_REAL.
    v_default = validate_upload_bytes(pdf_bytes, "lab.pdf", medibrief_env="local")
    assert v_default.data_class is DataClass.PRIVATE_REAL

    # Public demo mode blocks arbitrary uploads (even if labeled SYNTHETIC without bundled flag).
    with pytest.raises(UploadNotAllowedError):
        validate_upload_bytes(pdf_bytes, "user_upload.pdf", medibrief_env="hf_demo")

    with pytest.raises(UploadNotAllowedError):
        validate_upload_bytes(
            pdf_bytes,
            "user_syn.pdf",
            medibrief_env="hf_demo",
            data_class=DataClass.SYNTHETIC,
            is_bundled_sample=False,
        )

    with pytest.raises(UploadNotAllowedError):
        validate_upload_bytes(
            pdf_bytes,
            "bundled_private.pdf",
            medibrief_env="hf_demo",
            data_class=DataClass.PRIVATE_REAL,
            is_bundled_sample=True,
        )

    # Pre-bundled SYNTHETIC samples are allowed in hf_demo mode.
    v_demo = validate_upload_bytes(
        pdf_bytes,
        "sample_lab.pdf",
        medibrief_env="hf_demo",
        data_class=DataClass.SYNTHETIC,
        is_bundled_sample=True,
    )
    assert v_demo.data_class is DataClass.SYNTHETIC


def test_ephemeral_upload_file_is_always_purged_even_on_exception() -> None:
    captured_path: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with ephemeral_upload_file(b"%PDF-1.7 test", suffix=".pdf") as temp_path:
            captured_path = temp_path
            assert temp_path.exists()
            raise RuntimeError("boom")

    assert captured_path is not None
    assert not captured_path.exists()


def test_native_pdf_enforces_25_page_limit() -> None:
    pdf_26 = _make_multipage_pdf(26)
    pipe = DocumentIngestionPipeline(
        native_engine=NativePdfEngine(max_pages=25),
        docling_engine=_StubDocling(),
        paddle_engine=_StubPaddle(),
    )
    with pytest.raises(PageLimitExceededError):
        pipe.ingest_bytes(pdf_26, "too_many_pages.pdf", data_class=DataClass.SYNTHETIC)


@pytest.mark.parametrize(
    "builder",
    [build_synthetic_us_report, build_synthetic_indian_report],
)
def test_tier1_pypdfium2_fast_path_achieves_high_accuracy_and_normalized_bboxes(
    builder: Any,
) -> None:
    spec = builder()
    pdf_bytes = render_native_pdf_bytes(spec)
    stub_docling = _StubDocling()
    stub_paddle = _StubPaddle()

    pipe = DocumentIngestionPipeline(
        native_engine=NativePdfEngine(),
        docling_engine=stub_docling,
        paddle_engine=stub_paddle,
    )

    doc = pipe.ingest_bytes(pdf_bytes, f"{spec.report_id}_native.pdf")
    # Default fail-closed DataClass is PRIVATE_REAL when caller omits data_class.
    assert doc.data_class is DataClass.PRIVATE_REAL
    assert doc.ocr_engine_used is OCREngine.PYPDFIUM2
    assert doc.is_readable is True
    assert doc.page_count == 1
    assert stub_docling.calls == 0
    assert stub_paddle.calls == 0

    # QG-1 native PDF threshold: >= 95% exact token match.
    match_rate = _token_match_rate(doc.full_text, spec.expected_tokens)
    assert match_rate >= 95.0, f"Expected >= 95% native match, got {match_rate}%"

    # Verify normalized [0.0, 1.0] bounding boxes preserved on page 1.
    assert len(doc.pages[0].blocks) > 5
    for blk in doc.pages[0].blocks:
        assert blk.page_num == 1
        assert 0.0 <= blk.bbox.x0 <= blk.bbox.x1 <= 1.0
        assert 0.0 <= blk.bbox.y0 <= blk.bbox.y1 <= 1.0


def test_scanned_pdf_escalates_from_tier1_to_tier2a_docling_without_paddle_when_clean() -> None:
    spec = build_synthetic_indian_report()
    scan_pdf = render_degraded_scan_bytes(render_native_pdf_bytes(spec), output_format="pdf")
    docling_page = _make_page(
        "SGPT (ALT) 84 U/L High. Serum Potassium 6.4 mmol/L Critical. Hemoglobin 11.1 g/dL.",
        engine=OCREngine.DOCLING,
        quality=0.88,
    )
    stub_docling = _StubDocling(pages=[docling_page])
    stub_paddle = _StubPaddle()

    pipe = DocumentIngestionPipeline(
        native_engine=NativePdfEngine(),
        docling_engine=stub_docling,
        paddle_engine=stub_paddle,
    )
    doc = pipe.ingest_bytes(scan_pdf, "scan.pdf", data_class=DataClass.SYNTHETIC)

    assert doc.data_class is DataClass.SYNTHETIC
    assert doc.ocr_engine_used is OCREngine.DOCLING
    assert doc.is_readable is True
    assert stub_docling.calls == 1
    assert stub_paddle.calls == 0


def test_low_quality_docling_escalates_to_tier2b_paddleocr_fallback() -> None:
    png_bytes = render_blank_unreadable_image_bytes()
    weak_docling = _make_page("x ? #", engine=OCREngine.DOCLING, quality=0.18)
    strong_paddle = _make_page(
        "SGPT (ALT) 84 U/L Reference Range 7 - 56 Flag H. Potassium 6.4 mmol/L HH.",
        engine=OCREngine.PADDLEOCR,
        quality=0.91,
    )
    stub_docling = _StubDocling(pages=[weak_docling])
    stub_paddle = _StubPaddle(pages=[strong_paddle])

    pipe = DocumentIngestionPipeline(
        docling_engine=stub_docling,
        paddle_engine=stub_paddle,
    )
    doc = pipe.ingest_bytes(png_bytes, "skewed_scan.png", data_class=DataClass.SYNTHETIC)

    assert stub_docling.calls == 1
    assert stub_paddle.calls == 1
    assert doc.ocr_engine_used is OCREngine.PADDLEOCR
    assert doc.is_readable is True
    assert "SGPT (ALT) 84" in doc.full_text


def test_docling_runtime_failure_escalates_gracefully_to_paddle_and_unreadable_flags() -> None:
    png_bytes = render_blank_unreadable_image_bytes()
    stub_docling = _StubDocling(error=OCREngineError("simulated docling crash"))
    blank_paddle = _make_page("", engine=OCREngine.PADDLEOCR, quality=0.0)
    stub_paddle = _StubPaddle(pages=[blank_paddle])

    pipe = DocumentIngestionPipeline(
        docling_engine=stub_docling,
        paddle_engine=stub_paddle,
    )
    doc = pipe.ingest_bytes(png_bytes, "blank.png", data_class=DataClass.SYNTHETIC)

    assert stub_docling.calls == 1
    assert stub_paddle.calls == 1
    assert doc.is_readable is False
    assert any("unreadable" in w.lower() for w in doc.warnings)


def test_bbox_normalization_quality_scorer_and_paddle_v3_v2_parsers() -> None:
    # Bottom-left PDF coordinate inversion check.
    bbox = BBox.from_pixels(50, 700, 250, 750, width=500, height=1000, bottom_left_origin=True)
    assert bbox.x0 == 0.1
    assert bbox.x1 == 0.5
    assert bbox.y0 == 0.25
    assert bbox.y1 == 0.3

    q_good = score_page_quality(
        "Hemoglobin 11.1 g/dL Reference Range 12.0 - 15.5 Low. Serum Potassium 6.4 mmol/L."
    )
    assert q_good.passes_native_fast_path is True
    assert q_good.is_readable is True

    q_bad = score_page_quality("\ufffd\ufffd\ufffd ???")
    assert q_bad.is_readable is False
    assert q_bad.passes_native_fast_path is False

    # PaddleOCR 3.x dict format parsing
    v3_out = [
        {
            "rec_texts": ["SGPT (ALT) 84 U/L", "Potassium 6.4 mmol/L"],
            "rec_scores": [0.97, 0.94],
            "dt_polys": [
                [[10, 20], [200, 20], [200, 45], [10, 45]],
                [[10, 60], [220, 60], [220, 85], [10, 85]],
            ],
        }
    ]
    blocks_v3, confs_v3 = PaddleOcrEngine._parse_result_blocks(
        v3_out, page_num=1, width=1000.0, height=1000.0
    )
    assert len(blocks_v3) == 2
    assert blocks_v3[0].text == "SGPT (ALT) 84 U/L"
    assert confs_v3 == [0.97, 0.94]

    # Legacy PaddleOCR 2.x list format parsing
    v2_out = [[[[[10, 20], [200, 20], [200, 45], [10, 45]], ("HbA1c 5.6%", 0.92)]]]
    blocks_v2, confs_v2 = PaddleOcrEngine._parse_result_blocks(
        v2_out, page_num=1, width=1000.0, height=1000.0
    )
    assert len(blocks_v2) == 1
    assert blocks_v2[0].text == "HbA1c 5.6%"
    assert confs_v2 == [0.92]

    # Docling bbox conversion helper check
    class _FakeDoclingBBox:
        l = 100.0  # noqa: E741
        r = 400.0
        t = 800.0
        b = 700.0
        coord_origin = "BOTTOMLEFT"

    d_bbox = DoclingOcrEngine._convert_docling_bbox(_FakeDoclingBBox(), width=1000.0, height=1000.0)
    assert d_bbox.x0 == 0.1
    assert d_bbox.y0 == 0.2
    assert d_bbox.x1 == 0.4
    assert d_bbox.y1 == 0.3
