"""Tier 2B fallback OCR engine using PaddleOCR 3.x on local CPU for degraded scans."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

from medibrief.ingest.pdf_native import render_pdf_to_pil_images
from medibrief.ingest.quality import score_page_quality
from medibrief.ingest.schemas import (
    BBox,
    BlockType,
    IngestedPage,
    OCREngine,
    OCREngineError,
    TextBlock,
)
from medibrief.ingest.validation import MAX_PAGE_COUNT


class PaddleOcrEngine:
    """Lazy-loaded local CPU PaddleOCR fallback for skewed or degraded medical scans."""

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        lang: str = "en",
        dpi: int = 200,
        max_pages: int = MAX_PAGE_COUNT,
        det_model_name: str | None = "PP-OCRv5_mobile_det",
        rec_model_name: str | None = "PP-OCRv5_mobile_rec",
        enable_mkldnn: bool = False,
    ) -> None:
        self._models_dir = models_dir or Path("./data/models")
        self._lang = lang
        self._dpi = dpi
        self._max_pages = max_pages
        self._det_model_name = det_model_name
        self._rec_model_name = rec_model_name
        self._enable_mkldnn = enable_mkldnn
        self._ocr: Any | None = None

    def _ensure_ocr(self) -> Any:
        if self._ocr is not None:
            return self._ocr

        # Keep downloaded PaddleOCR / PaddleX weights on D: drive (DEC-014).
        paddle_dir = (self._models_dir / "paddle").resolve()
        paddle_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(paddle_dir))
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        if not self._enable_mkldnn:
            # Avoid PaddlePaddle 3.x Windows oneDNN PIR ConvertPirAttribute2RuntimeAttribute bug.
            os.environ.setdefault("FLAGS_use_mkldnn", "0")

        from paddleocr import PaddleOCR

        kwargs: dict[str, Any] = {
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "enable_mkldnn": self._enable_mkldnn,
        }
        if self._det_model_name:
            kwargs["text_detection_model_name"] = self._det_model_name
        if self._rec_model_name:
            kwargs["text_recognition_model_name"] = self._rec_model_name
        if not self._det_model_name and not self._rec_model_name:
            kwargs["lang"] = self._lang

        self._ocr = PaddleOCR(**kwargs)
        return self._ocr

    def parse(self, file_path: Path, *, mime_type: str) -> list[IngestedPage]:
        """Run PaddleOCR line detection & recognition over an image or rasterized PDF."""
        import numpy as np
        from PIL import Image

        if mime_type == "application/pdf":
            page_images = render_pdf_to_pil_images(
                file_path,
                dpi=self._dpi,
                max_pages=self._max_pages,
            )
        else:
            with Image.open(file_path) as loaded:
                rgb = loaded.convert("RGB")
                rgb.load()
            page_images = [(1, rgb)]

        try:
            ocr_client = self._ensure_ocr()
        except Exception as exc:
            raise OCREngineError(f"Failed to initialize PaddleOCR engine: {exc}") from exc

        pages: list[IngestedPage] = []
        for page_num, pil_img in page_images:
            width = float(pil_img.width)
            height = float(pil_img.height)
            np_img = np.asarray(pil_img)

            try:
                raw_out = self._run_inference(ocr_client, np_img)
            except Exception as exc:
                raise OCREngineError(
                    f"PaddleOCR inference failed on page {page_num}: {exc}"
                ) from exc

            blocks, confidences = self._parse_result_blocks(
                raw_out,
                page_num=page_num,
                width=width,
                height=height,
            )
            # Sort extracted blocks in reading order (top-to-bottom, left-to-right).
            blocks.sort(key=lambda b: (round(b.bbox.y0, 2), b.bbox.x0))
            page_text = "\n".join(b.text for b in blocks).strip()
            mean_conf = (
                round(sum(confidences) / len(confidences), 4) if confidences else None
            )
            quality = score_page_quality(page_text, mean_confidence=mean_conf)

            pages.append(
                IngestedPage(
                    page_num=page_num,
                    width=width,
                    height=height,
                    text=page_text,
                    blocks=blocks,
                    tables=[],
                    char_count=quality.char_count,
                    engine_used=OCREngine.PADDLEOCR,
                    quality_score=quality.quality_score,
                    mean_confidence=mean_conf,
                )
            )
        return pages

    def release(self) -> None:
        """Release lazy-loaded PaddleOCR models from RAM after fallback execution."""
        self._ocr = None
        gc.collect()

    @staticmethod
    def _run_inference(ocr_client: Any, np_img: Any) -> Any:
        if hasattr(ocr_client, "predict"):
            return list(ocr_client.predict(np_img))
        return ocr_client.ocr(np_img)

    @staticmethod
    def _parse_result_blocks(
        raw_out: Any,
        *,
        page_num: int,
        width: float,
        height: float,
    ) -> tuple[list[TextBlock], list[float]]:
        """Normalize PaddleOCR 3.x (dict/Result object) and legacy 2.x polygon outputs."""
        blocks: list[TextBlock] = []
        confidences: list[float] = []

        if not raw_out:
            return blocks, confidences

        for entry in raw_out:
            if entry is None:
                continue

            # PaddleOCR 3.x / PaddleX OCRResult (mapping-like or .json attribute)
            data_map: dict[str, Any] | None = None
            if isinstance(entry, dict):
                data_map = entry
            elif hasattr(entry, "get") and callable(entry.get):
                data_map = entry
            elif hasattr(entry, "json") and isinstance(entry.json, dict):
                data_map = entry.json.get("res", entry.json)

            if data_map is not None and "rec_texts" in data_map:
                texts = data_map.get("rec_texts") or []
                scores = data_map.get("rec_scores") or []
                polys = data_map.get("dt_polys") or data_map.get("rec_polys") or []
                for idx, raw_text in enumerate(texts):
                    txt = str(raw_text or "").strip()
                    if not txt:
                        continue
                    score = float(scores[idx]) if idx < len(scores) else 0.85
                    score = min(max(score, 0.0), 1.0)
                    poly = polys[idx] if idx < len(polys) else None
                    bbox = _polygon_to_bbox(poly, width=width, height=height)
                    blocks.append(
                        TextBlock(
                            text=txt,
                            page_num=page_num,
                            bbox=bbox,
                            block_type=BlockType.TEXT,
                            confidence=round(score, 4),
                        )
                    )
                    confidences.append(score)
                continue

            # Legacy PaddleOCR 2.x nested list: [[poly, (text, conf)], ...]
            if isinstance(entry, list):
                for line in entry:
                    if not isinstance(line, (list, tuple)) or len(line) < 2:
                        continue
                    poly, rec = line[0], line[1]
                    if not isinstance(rec, (list, tuple)) or len(rec) < 2:
                        continue
                    txt = str(rec[0] or "").strip()
                    if not txt:
                        continue
                    score = min(max(float(rec[1]), 0.0), 1.0)
                    bbox = _polygon_to_bbox(poly, width=width, height=height)
                    blocks.append(
                        TextBlock(
                            text=txt,
                            page_num=page_num,
                            bbox=bbox,
                            block_type=BlockType.TEXT,
                            confidence=round(score, 4),
                        )
                    )
                    confidences.append(score)

        return blocks, confidences


def _polygon_to_bbox(poly: Any, *, width: float, height: float) -> BBox:
    if poly is None:
        return BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
    try:
        pts = list(poly)
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        if not xs or not ys:
            return BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
        return BBox.from_pixels(
            min(xs),
            min(ys),
            max(xs),
            max(ys),
            width=width,
            height=height,
            bottom_left_origin=False,
        )
    except Exception:
        return BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
