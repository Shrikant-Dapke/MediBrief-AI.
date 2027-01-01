"""Tier 2A layout & table OCR engine using Docling (TableFormer + RapidOCR) on local CPU."""

from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Any

from medibrief.ingest.quality import score_page_quality
from medibrief.ingest.schemas import (
    BBox,
    BlockType,
    ExtractedTable,
    IngestedPage,
    OCREngine,
    OCREngineError,
    TableCell,
    TextBlock,
)

logger = logging.getLogger(__name__)


class DoclingOcrEngine:
    """Lazy-loaded Docling converter preserving table grids and normalized bounding boxes."""

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        do_table_structure: bool = True,
        force_full_page_ocr: bool = False,
    ) -> None:
        self._models_dir = models_dir or Path("./data/models")
        self._do_table_structure = do_table_structure
        self._force_full_page_ocr = force_full_page_ocr
        self._converter: Any | None = None

    def _ensure_converter(self) -> Any:
        if self._converter is not None:
            return self._converter

        # Keep downloaded Docling/HuggingFace model artifacts on D: drive (DEC-014).
        hf_dir = (self._models_dir / "hf").resolve()
        hf_hub_dir = hf_dir / "hub"
        hf_hub_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(hf_dir))
        os.environ.setdefault("HF_HUB_CACHE", str(hf_hub_dir))
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        # Sync huggingface_hub runtime constants (which may have been imported earlier)
        # and work around huggingface_hub's Windows multithreaded symlink-check race in
        # snapshot_download() by probing symlink support once on the main thread.
        try:
            import huggingface_hub.constants as hf_const
            import huggingface_hub.file_download as hf_dl

            prev_cache = Path(hf_const.HF_HUB_CACHE)
            hf_const.HF_HOME = str(hf_dir)
            hf_const.HF_HUB_CACHE = str(hf_hub_dir)
            hf_const.HF_HUB_DISABLE_SYMLINKS_WARNING = True
            if os.name == "nt":
                roots = {hf_hub_dir, prev_cache}
                for root in roots:
                    for repo_dir_name in (
                        "models--docling-project--docling-models",
                        "models--docling-project--docling-layout-heron",
                        "models--docling-project--docling-layout-egret-large",
                        "models--ds4sd--docling-models",
                    ):
                        target = root / repo_dir_name
                        target.mkdir(parents=True, exist_ok=True)
                        hf_dl.are_symlinks_supported(str(target))
        except Exception as exc:
            logger.debug("Skipped huggingface_hub symlink pre-warm: %s", exc)

        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
        from docling.document_converter import (
            DocumentConverter,
            ImageFormatOption,
            PdfFormatOption,
        )

        ocr_options = RapidOcrOptions(lang=["en"])
        pipeline_options = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=self._do_table_structure,
            ocr_options=ocr_options,
            accelerator_options=AcceleratorOptions(
                num_threads=4,
                device=AcceleratorDevice.CPU,
            ),
        )
        if self._force_full_page_ocr and hasattr(ocr_options, "force_full_page_ocr"):
            ocr_options.force_full_page_ocr = True

        self._converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.IMAGE],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_options),
            },
        )
        return self._converter

    def parse(self, file_path: Path) -> list[IngestedPage]:
        """Run Docling layout, TableFormer, and RapidOCR extraction on a PDF or image."""
        try:
            converter = self._ensure_converter()
            result = converter.convert(str(file_path))
            doc = result.document
        except Exception as exc:
            raise OCREngineError(f"Docling OCR conversion failed: {exc}") from exc

        page_dims: dict[int, tuple[float, float]] = {}
        raw_pages = getattr(doc, "pages", None) or {}
        for pno, pinfo in raw_pages.items():
            size = getattr(pinfo, "size", None)
            w = float(getattr(size, "width", 1000.0) or 1000.0)
            h = float(getattr(size, "height", 1000.0) or 1000.0)
            page_dims[int(pno)] = (max(w, 1.0), max(h, 1.0))

        if not page_dims:
            page_dims[1] = (1000.0, 1000.0)

        blocks_by_page: dict[int, list[TextBlock]] = {p: [] for p in page_dims}
        tables_by_page: dict[int, list[ExtractedTable]] = {p: [] for p in page_dims}
        lines_by_page: dict[int, list[str]] = {p: [] for p in page_dims}

        for item in getattr(doc, "texts", None) or []:
            text = str(getattr(item, "text", "") or "").strip()
            if not text:
                continue
            prov_list = getattr(item, "prov", None) or []
            pno = int(getattr(prov_list[0], "page_no", 1)) if prov_list else 1
            if pno not in page_dims:
                page_dims[pno] = (1000.0, 1000.0)
                blocks_by_page[pno] = []
                tables_by_page[pno] = []
                lines_by_page[pno] = []
            w, h = page_dims[pno]
            bbox = self._convert_docling_bbox(
                getattr(prov_list[0], "bbox", None) if prov_list else None,
                width=w,
                height=h,
            )
            label = str(getattr(item, "label", "") or "").lower()
            btype = BlockType.HEADING if "header" in label or "title" in label else BlockType.TEXT
            blocks_by_page[pno].append(
                TextBlock(
                    text=text,
                    page_num=pno,
                    bbox=bbox,
                    block_type=btype,
                    confidence=0.90,
                )
            )
            lines_by_page[pno].append(text)

        for tbl in getattr(doc, "tables", None) or []:
            prov_list = getattr(tbl, "prov", None) or []
            pno = int(getattr(prov_list[0], "page_no", 1)) if prov_list else 1
            if pno not in page_dims:
                page_dims[pno] = (1000.0, 1000.0)
                blocks_by_page[pno] = []
                tables_by_page[pno] = []
                lines_by_page[pno] = []
            w, h = page_dims[pno]
            extracted_table = self._extract_table(tbl, page_num=pno, width=w, height=h)
            if extracted_table is not None:
                tables_by_page[pno].append(extracted_table)
                for row in extracted_table.rows:
                    row_line = " | ".join(cell for cell in row if cell.strip())
                    if row_line:
                        lines_by_page[pno].append(row_line)

        pages: list[IngestedPage] = []
        for pno in sorted(page_dims):
            w, h = page_dims[pno]
            page_text = "\n".join(lines_by_page[pno]).strip()
            if not page_text and len(page_dims) == 1:
                try:
                    page_text = str(doc.export_to_markdown() or "").strip()
                except Exception:
                    page_text = ""

            quality = score_page_quality(page_text)
            pages.append(
                IngestedPage(
                    page_num=pno,
                    width=w,
                    height=h,
                    text=page_text,
                    blocks=blocks_by_page[pno],
                    tables=tables_by_page[pno],
                    char_count=quality.char_count,
                    engine_used=OCREngine.DOCLING,
                    quality_score=quality.quality_score,
                    mean_confidence=None,
                )
            )
        return pages

    def release(self) -> None:
        """Release lazy-loaded Docling models to keep laptop RAM usage low (TRD §2)."""
        self._converter = None
        gc.collect()

    @staticmethod
    def _convert_docling_bbox(raw_bbox: Any, *, width: float, height: float) -> BBox:
        if raw_bbox is None:
            return BBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0)
        left = float(getattr(raw_bbox, "l", 0.0))
        right = float(getattr(raw_bbox, "r", width))
        top = float(getattr(raw_bbox, "t", 0.0))
        bottom = float(getattr(raw_bbox, "b", height))
        origin = str(getattr(raw_bbox, "coord_origin", "BOTTOMLEFT")).upper()
        is_bottom_left = "BOTTOM" in origin
        if is_bottom_left:
            return BBox.from_pixels(
                left, bottom, right, top, width=width, height=height, bottom_left_origin=True
            )
        return BBox.from_pixels(
            left, top, right, bottom, width=width, height=height, bottom_left_origin=False
        )

    def _extract_table(
        self,
        tbl: Any,
        *,
        page_num: int,
        width: float,
        height: float,
    ) -> ExtractedTable | None:
        data = getattr(tbl, "data", None)
        if data is None:
            return None

        grid = getattr(data, "grid", None) or []
        cells_raw = getattr(data, "table_cells", None) or []
        rows: list[list[str]] = []
        headers: list[str] = []
        cells: list[TableCell] = []

        if grid:
            for r_idx, grid_row in enumerate(grid):
                row_vals = [str(getattr(c, "text", "") or "").strip() for c in grid_row]
                if r_idx == 0 and any(getattr(c, "column_header", False) for c in grid_row):
                    headers = row_vals
                rows.append(row_vals)
                for c_idx, cell_obj in enumerate(grid_row):
                    cell_text = str(getattr(cell_obj, "text", "") or "").strip()
                    cell_bbox_raw = getattr(cell_obj, "bbox", None)
                    cell_bbox = (
                        self._convert_docling_bbox(cell_bbox_raw, width=width, height=height)
                        if cell_bbox_raw is not None
                        else None
                    )
                    cells.append(
                        TableCell(
                            row_idx=r_idx,
                            col_idx=c_idx,
                            text=cell_text,
                            bbox=cell_bbox,
                            is_header=bool(getattr(cell_obj, "column_header", False)),
                        )
                    )
        elif cells_raw:
            num_r = int(getattr(data, "num_rows", 0) or 0)
            num_c = int(getattr(data, "num_cols", 0) or 0)
            matrix = [["" for _ in range(num_c)] for _ in range(num_r)]
            for cell_obj in cells_raw:
                r0 = int(getattr(cell_obj, "start_row_offset_idx", 0) or 0)
                c0 = int(getattr(cell_obj, "start_col_offset_idx", 0) or 0)
                txt = str(getattr(cell_obj, "text", "") or "").strip()
                if 0 <= r0 < num_r and 0 <= c0 < num_c:
                    matrix[r0][c0] = txt
                cells.append(
                    TableCell(
                        row_idx=r0,
                        col_idx=c0,
                        text=txt,
                        is_header=bool(getattr(cell_obj, "column_header", False)),
                    )
                )
            rows = matrix
            if rows:
                headers = rows[0]

        if not rows:
            return None

        prov_list = getattr(tbl, "prov", None) or []
        tbl_bbox = (
            self._convert_docling_bbox(
                getattr(prov_list[0], "bbox", None), width=width, height=height
            )
            if prov_list
            else None
        )
        num_cols = max((len(r) for r in rows), default=0)
        return ExtractedTable(
            page_num=page_num,
            num_rows=len(rows),
            num_cols=num_cols,
            headers=headers or rows[0],
            rows=rows,
            cells=cells,
            bbox=tbl_bbox,
        )
