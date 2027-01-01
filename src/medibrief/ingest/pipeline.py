"""Two-tier local PDF & OCR document ingestion pipeline (pypdfium2 -> Docling -> PaddleOCR).

Implements SYSTEM_ARCHITECTURE.md §4 and DEC-007:
1. Validates MIME magic bytes, file size <= 20 MB, page count <= 25, and hf_demo lockout.
2. Stores raw upload bytes only in an ephemeral temp file purged unconditionally in finally.
3. Tier 1 Fast Path (pypdfium2): extracts native digital PDF text + bboxes with 0 OCR errors.
4. Tier 2A (Docling: TableFormer + RapidOCR): handles scans, images, and broken PDF text layers.
5. Tier 2B (PaddleOCR fallback): runs when Docling quality falls below OCR_QUALITY_THRESHOLD
   or fails, re-scores, and keeps the higher-quality extraction.
6. Preserves fail-closed DataClass (default DataClass.PRIVATE_REAL) unconditionally.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Protocol

from medibrief.ingest.docling_engine import DoclingOcrEngine
from medibrief.ingest.paddle_engine import PaddleOcrEngine
from medibrief.ingest.pdf_native import NativePdfEngine
from medibrief.ingest.quality import OCR_QUALITY_THRESHOLD, UNREADABLE_QUALITY_THRESHOLD
from medibrief.ingest.schemas import (
    IngestedDocument,
    IngestedPage,
    OCREngine,
    OCREngineError,
)
from medibrief.ingest.validation import (
    MAX_FILE_SIZE_BYTES,
    ephemeral_upload_file,
    validate_upload_bytes,
)
from medibrief.privacy.data_class import DataClass

logger = logging.getLogger(__name__)


class NativeParserProtocol(Protocol):
    def parse(self, pdf_path: Path) -> tuple[list[IngestedPage], bool]: ...


class DoclingParserProtocol(Protocol):
    def parse(self, file_path: Path) -> list[IngestedPage]: ...


class PaddleParserProtocol(Protocol):
    def parse(self, file_path: Path, *, mime_type: str) -> list[IngestedPage]: ...


def _mean_quality(pages: list[IngestedPage]) -> float:
    if not pages:
        return 0.0
    return round(sum(p.quality_score for p in pages) / len(pages), 4)


def _summarize_engine(pages: list[IngestedPage]) -> OCREngine:
    engines = {p.engine_used for p in pages if p.engine_used is not OCREngine.NONE}
    if not engines:
        return OCREngine.NONE
    if len(engines) == 1:
        return next(iter(engines))
    return OCREngine.MIXED


class DocumentIngestionPipeline:
    """Orchestrates validated, ephemeral, fail-closed local PDF and image ingestion."""

    def __init__(
        self,
        *,
        native_engine: NativeParserProtocol | None = None,
        docling_engine: DoclingParserProtocol | None = None,
        paddle_engine: PaddleParserProtocol | None = None,
        models_dir: Path | None = None,
        medibrief_env: str = "local",
        max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
        ocr_quality_threshold: float = OCR_QUALITY_THRESHOLD,
        unreadable_threshold: float = UNREADABLE_QUALITY_THRESHOLD,
        enable_paddle_fallback: bool = True,
    ) -> None:
        self._native = native_engine or NativePdfEngine()
        self._docling = docling_engine or DoclingOcrEngine(models_dir=models_dir)
        self._paddle = paddle_engine or PaddleOcrEngine(models_dir=models_dir)
        self._medibrief_env = medibrief_env
        self._max_file_size_bytes = max_file_size_bytes
        self._ocr_quality_threshold = ocr_quality_threshold
        self._unreadable_threshold = unreadable_threshold
        self._enable_paddle_fallback = enable_paddle_fallback

    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        claimed_mime: str | None = None,
        data_class: DataClass | str | None = None,
        is_bundled_sample: bool = False,
        force_ocr: bool = False,
        document_id: str | None = None,
    ) -> IngestedDocument:
        """Validate and parse an uploaded PDF or image with guaranteed ephemeral cleanup."""
        t0 = time.perf_counter()
        validated = validate_upload_bytes(
            data,
            filename,
            claimed_mime=claimed_mime,
            medibrief_env=self._medibrief_env,
            data_class=data_class,
            is_bundled_sample=is_bundled_sample,
            max_size_bytes=self._max_file_size_bytes,
        )
        doc_id = document_id or str(uuid.uuid4())
        warnings: list[str] = []

        with ephemeral_upload_file(data, suffix=validated.extension) as temp_path:
            pages = self._dispatch_tiers(
                temp_path,
                mime_type=validated.mime_type,
                force_ocr=force_ocr,
                warnings=warnings,
            )

        mean_q = _mean_quality(pages)
        full_text = "\n\n".join(p.text for p in pages if p.text.strip()).strip()
        is_readable = bool(full_text) and mean_q >= self._unreadable_threshold
        if not is_readable:
            warnings.append(
                "Document appears unreadable or blank after local parsing/OCR "
                f"(quality_score={mean_q:.2f})."
            )

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return IngestedDocument(
            document_id=doc_id,
            filename_sanitized=validated.filename_sanitized,
            mime_type=validated.mime_type,
            sha256_hash=validated.sha256_hash,
            file_size_bytes=validated.file_size_bytes,
            page_count=len(pages),
            data_class=validated.data_class,
            ocr_engine_used=_summarize_engine(pages),
            ocr_quality_score=mean_q,
            is_readable=is_readable,
            pages=pages,
            full_text=full_text,
            warnings=warnings,
            processing_ms=elapsed_ms,
        )

    def ingest_file(
        self,
        path: Path,
        *,
        data_class: DataClass | str | None = None,
        is_bundled_sample: bool = False,
        force_ocr: bool = False,
        document_id: str | None = None,
    ) -> IngestedDocument:
        """Convenience wrapper reading a local file path into ingest_bytes()."""
        raw = path.read_bytes()
        return self.ingest_bytes(
            raw,
            path.name,
            data_class=data_class,
            is_bundled_sample=is_bundled_sample,
            force_ocr=force_ocr,
            document_id=document_id,
        )

    def _dispatch_tiers(
        self,
        temp_path: Path,
        *,
        mime_type: str,
        force_ocr: bool,
        warnings: list[str],
    ) -> list[IngestedPage]:
        native_pages: list[IngestedPage] = []

        # Tier 1: Native digital PDF fast path via pypdfium2 (also enforces <= 25 page limit).
        if mime_type == "application/pdf":
            native_pages, passes_fast_path = self._native.parse(temp_path)
            if passes_fast_path and not force_ocr:
                return native_pages
            warnings.append(
                "PDF did not pass native text fast-path (scanned or complex layout); "
                "escalating to Tier 2A Docling OCR."
            )

        # Tier 2A: Docling (TableFormer + RapidOCR)
        docling_pages: list[IngestedPage] = []
        docling_quality = 0.0
        try:
            docling_pages = self._docling.parse(temp_path)
            docling_quality = _mean_quality(docling_pages)
        except OCREngineError as exc:
            logger.warning("Docling OCR failed; escalating to PaddleOCR fallback: %s", exc)
            warnings.append(f"Docling OCR failed ({exc}); escalated to PaddleOCR fallback.")

        if docling_pages and docling_quality >= self._ocr_quality_threshold:
            return docling_pages

        # Tier 2B: PaddleOCR fallback when Docling score < threshold or failed.
        paddle_pages: list[IngestedPage] = []
        paddle_quality = 0.0
        if self._enable_paddle_fallback:
            if docling_pages:
                warnings.append(
                    f"Docling OCR quality ({docling_quality:.2f}) below threshold "
                    f"({self._ocr_quality_threshold:.2f}); invoking PaddleOCR fallback."
                )
            try:
                paddle_pages = self._paddle.parse(temp_path, mime_type=mime_type)
                paddle_quality = _mean_quality(paddle_pages)
            except OCREngineError as exc:
                logger.warning("PaddleOCR fallback failed: %s", exc)
                warnings.append(f"PaddleOCR fallback failed ({exc}).")

        # Pick the highest-quality local result available.
        candidates = [
            (paddle_quality, paddle_pages),
            (docling_quality, docling_pages),
            (_mean_quality(native_pages), native_pages),
        ]
        candidates.sort(key=lambda item: item[0], reverse=True)
        best_pages = candidates[0][1]
        return best_pages
