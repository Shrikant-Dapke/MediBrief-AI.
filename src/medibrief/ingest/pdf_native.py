"""Tier 1 fast-path native PDF parser using permissive pypdfium2 (Apache/BSD)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from medibrief.ingest.quality import score_page_quality
from medibrief.ingest.schemas import (
    BBox,
    BlockType,
    IngestedPage,
    OCREngine,
    PageLimitExceededError,
    TextBlock,
)
from medibrief.ingest.validation import MAX_PAGE_COUNT


class NativePdfEngine:
    """Extracts embedded text and normalized word/line bounding boxes via pypdfium2."""

    def __init__(self, *, max_pages: int = MAX_PAGE_COUNT) -> None:
        self._max_pages = max_pages

    def parse(self, pdf_path: Path) -> tuple[list[IngestedPage], bool]:
        """Parse a PDF via pypdfium2.

        Returns (pages, all_pages_pass_fast_path). Raises PageLimitExceededError if the PDF
        exceeds max_pages.
        """
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            page_count = len(doc)
            if page_count > self._max_pages:
                raise PageLimitExceededError(
                    f"PDF has {page_count} pages, exceeding the maximum allowed "
                    f"limit of {self._max_pages} pages."
                )

            pages: list[IngestedPage] = []
            all_fast_path = page_count > 0

            for page_idx in range(page_count):
                page = doc[page_idx]
                try:
                    width, height = page.get_size()
                    width_f = max(float(width), 1.0)
                    height_f = max(float(height), 1.0)
                    textpage = page.get_textpage()
                    try:
                        raw_text = (textpage.get_text_bounded() or "").replace("\r\n", "\n").strip()
                        blocks = self._extract_blocks(
                            textpage,
                            page_num=page_idx + 1,
                            width=width_f,
                            height=height_f,
                        )
                    finally:
                        textpage.close()
                finally:
                    page.close()

                quality = score_page_quality(raw_text)
                if not quality.passes_native_fast_path:
                    all_fast_path = False

                pages.append(
                    IngestedPage(
                        page_num=page_idx + 1,
                        width=width_f,
                        height=height_f,
                        text=raw_text,
                        blocks=blocks,
                        tables=[],
                        char_count=quality.char_count,
                        engine_used=OCREngine.PYPDFIUM2,
                        quality_score=quality.quality_score,
                        mean_confidence=1.0 if quality.char_count > 0 else 0.0,
                    )
                )

            return pages, all_fast_path
        finally:
            doc.close()

    @staticmethod
    def _extract_blocks(
        textpage: Any,
        *,
        page_num: int,
        width: float,
        height: float,
    ) -> list[TextBlock]:
        """Extract normalized top-left bounding boxes for each PDF text rectangle."""
        blocks: list[TextBlock] = []
        rect_count = int(textpage.count_rects())
        for rect_idx in range(rect_count):
            left, bottom, right, top = textpage.get_rect(rect_idx)
            # Small padding tolerance ensures boundary glyphs are included cleanly.
            span_text = (
                textpage.get_text_bounded(
                    left=left - 0.5,
                    bottom=bottom - 0.5,
                    right=right + 0.5,
                    top=top + 0.5,
                )
                or ""
            ).strip()
            if not span_text:
                continue
            bbox = BBox.from_pixels(
                float(left),
                float(bottom),
                float(right),
                float(top),
                width=width,
                height=height,
                bottom_left_origin=True,
            )
            blocks.append(
                TextBlock(
                    text=span_text,
                    page_num=page_num,
                    bbox=bbox,
                    block_type=BlockType.TEXT,
                    confidence=1.0,
                )
            )
        return blocks


def render_pdf_to_pil_images(
    pdf_path: Path,
    *,
    dpi: int = 200,
    max_pages: int = MAX_PAGE_COUNT,
) -> list[tuple[int, Any]]:
    """Render PDF pages to RGB Pillow images for image-based fallback OCR (PaddleOCR)."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    scale = dpi / 72.0
    rendered: list[tuple[int, Any]] = []
    try:
        page_count = len(doc)
        if page_count > max_pages:
            raise PageLimitExceededError(
                f"PDF has {page_count} pages, exceeding the maximum allowed "
                f"limit of {max_pages} pages."
            )
        for idx in range(page_count):
            page = doc[idx]
            try:
                bitmap = page.render(scale=scale)
                img = bitmap.to_pil().convert("RGB")
                rendered.append((idx + 1, img))
            finally:
                page.close()
        return rendered
    finally:
        doc.close()
