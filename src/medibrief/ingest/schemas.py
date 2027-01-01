"""Typed schemas and exceptions for Medibrief AI's two-tier local PDF & OCR ingestion layer."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

from medibrief.privacy.data_class import DataClass


class OCREngine(StrEnum):
    """Local document parsing or OCR engine that produced a page or document."""

    PYPDFIUM2 = "pypdfium2"
    DOCLING = "docling"
    PADDLEOCR = "paddleocr"
    MIXED = "mixed"
    NONE = "none"


class BlockType(StrEnum):
    """Structural classification of an extracted layout block."""

    TEXT = "text"
    HEADING = "heading"
    TABLE_ROW = "table_row"
    TABLE_CELL = "table_cell"


class IngestionError(RuntimeError):
    """Base exception for local document validation, parsing, and OCR failures."""


class FileValidationError(IngestionError):
    """Raised when an uploaded document fails safety, size, page, or magic-byte checks."""


class UnsupportedFileTypeError(FileValidationError):
    """Raised when magic-byte inspection rejects an unsupported MIME type."""


class FileTooLargeError(FileValidationError):
    """Raised when an uploaded file exceeds the configured byte cap."""


class PageLimitExceededError(FileValidationError):
    """Raised when a PDF exceeds the maximum allowed page count."""


class UploadNotAllowedError(FileValidationError):
    """Raised when arbitrary uploads are blocked (e.g., MEDIBRIEF_ENV=hf_demo)."""


class OCREngineError(IngestionError):
    """Raised when a local OCR backend is unavailable or fails unexpectedly."""


class BBox(BaseModel):
    """Normalized top-left-origin bounding box with coordinates in [0.0, 1.0]."""

    x0: float = Field(ge=0.0, le=1.0)
    y0: float = Field(ge=0.0, le=1.0)
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ensure_ordered(self) -> BBox:
        if self.x1 < self.x0:
            self.x0, self.x1 = self.x1, self.x0
        if self.y1 < self.y0:
            self.y0, self.y1 = self.y1, self.y0
        return self

    @classmethod
    def from_pixels(
        cls,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        width: float,
        height: float,
        bottom_left_origin: bool = False,
    ) -> BBox:
        """Convert absolute pixel or PDF point coordinates into a clamped normalized BBox."""
        safe_w = max(width, 1.0)
        safe_h = max(height, 1.0)

        nx0 = min(max(x0 / safe_w, 0.0), 1.0)
        nx1 = min(max(x1 / safe_w, 0.0), 1.0)
        if bottom_left_origin:
            ny0 = min(max(1.0 - (y1 / safe_h), 0.0), 1.0)
            ny1 = min(max(1.0 - (y0 / safe_h), 0.0), 1.0)
        else:
            ny0 = min(max(y0 / safe_h, 0.0), 1.0)
            ny1 = min(max(y1 / safe_h, 0.0), 1.0)

        return cls(
            x0=round(min(nx0, nx1), 4),
            y0=round(min(ny0, ny1), 4),
            x1=round(max(nx0, nx1), 4),
            y1=round(max(ny0, ny1), 4),
        )


class TextBlock(BaseModel):
    """A single coordinate-mapped text span extracted from a document page."""

    text: str
    page_num: int = Field(ge=1)
    bbox: BBox
    block_type: BlockType = BlockType.TEXT
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TableCell(BaseModel):
    """A single cell inside a structured table extracted from a medical report."""

    row_idx: int = Field(ge=0)
    col_idx: int = Field(ge=0)
    text: str
    bbox: BBox | None = None
    is_header: bool = False


class ExtractedTable(BaseModel):
    """Grid-preserving table representation extracted by native parser or Docling TableFormer."""

    page_num: int = Field(ge=1)
    num_rows: int = Field(ge=0)
    num_cols: int = Field(ge=0)
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    cells: list[TableCell] = Field(default_factory=list)
    bbox: BBox | None = None


class IngestedPage(BaseModel):
    """Parsed representation of a single PDF page or uploaded medical image."""

    page_num: int = Field(ge=1)
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)
    text: str = ""
    blocks: list[TextBlock] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    char_count: int = Field(default=0, ge=0)
    engine_used: OCREngine = OCREngine.NONE
    quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    mean_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class IngestedDocument(BaseModel):
    """Complete output of local two-tier ingestion with fail-closed DataClass propagation.

    data_class defaults unconditionally to DataClass.PRIVATE_REAL so ingested uploads can
    never accidentally reach remote LLM endpoints unless explicitly classified as SYNTHETIC
    or PUBLIC.
    """

    document_id: str
    filename_sanitized: str
    mime_type: str
    sha256_hash: str
    file_size_bytes: int = Field(ge=0)
    page_count: int = Field(ge=0)
    data_class: DataClass = DataClass.PRIVATE_REAL
    ocr_engine_used: OCREngine = OCREngine.NONE
    ocr_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    is_readable: bool = False
    pages: list[IngestedPage] = Field(default_factory=list)
    full_text: str = ""
    warnings: list[str] = Field(default_factory=list)
    processing_ms: int = Field(default=0, ge=0)
