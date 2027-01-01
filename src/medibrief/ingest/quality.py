"""Deterministic native-PDF and OCR text quality scoring for two-tier escalation."""

from __future__ import annotations

import re
from dataclasses import dataclass

NATIVE_PDF_MIN_CHARS_PER_PAGE: int = 50
NATIVE_PDF_QUALITY_THRESHOLD: float = 0.72
OCR_QUALITY_THRESHOLD: float = 0.62
UNREADABLE_QUALITY_THRESHOLD: float = 0.25

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[./:-][A-Za-z0-9]+)*")
_MEDICAL_ANCHOR_RE = re.compile(
    r"\b(mg/dl|g/dl|u/l|iu/l|mmol/l|miu/l|pg/ml|ng/ml|%|hemoglobin|hba1c|glucose|"
    r"creatinine|potassium|sodium|cholesterol|bilirubin|sgpt|sgot|alt|ast|tsh|"
    r"platelets|wbc|rbc|reference|range|result|report|laboratory|lab|patient|"
    r"impression|findings|clinical|specimen|panel|normal|high|low)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PageQualityReport:
    """Breakdown of deterministic page text quality used for Tier-1/Tier-2 routing."""

    char_count: int
    word_count: int
    printable_ratio: float
    alnum_ratio: float
    replacement_ratio: float
    quality_score: float
    is_readable: bool
    passes_native_fast_path: bool
    passes_ocr_threshold: bool


def score_page_quality(
    text: str,
    *,
    mean_confidence: float | None = None,
    min_chars_readable: int = 15,
) -> PageQualityReport:
    """Compute a deterministic quality score in [0.0, 1.0] for extracted page text."""
    stripped = text.strip()
    char_count = len(stripped)
    if char_count == 0:
        return PageQualityReport(
            char_count=0,
            word_count=0,
            printable_ratio=0.0,
            alnum_ratio=0.0,
            replacement_ratio=0.0,
            quality_score=0.0,
            is_readable=False,
            passes_native_fast_path=False,
            passes_ocr_threshold=False,
        )

    non_ws = [ch for ch in stripped if not ch.isspace()]
    non_ws_count = max(len(non_ws), 1)
    printable_count = sum(1 for ch in non_ws if ch.isprintable() and ch != "\ufffd")
    alnum_count = sum(1 for ch in non_ws if ch.isalnum())
    replacement_count = sum(1 for ch in non_ws if ch == "\ufffd")

    printable_ratio = printable_count / non_ws_count
    alnum_ratio = alnum_count / non_ws_count
    replacement_ratio = replacement_count / non_ws_count

    words = _WORD_RE.findall(stripped)
    word_count = len(words)
    # Require meaningful multi-character tokens (prevents single-char OCR noise passing).
    substantial_words = [w for w in words if len(w) >= 2]
    substantial_ratio = len(substantial_words) / max(word_count, 1)

    # Length ramp reaches 1.0 at >= 80 non-whitespace characters.
    length_factor = min(non_ws_count / 80.0, 1.0)
    # Penalize gibberish symbol spam or replacement glyphs heavily.
    cleanliness = max(0.0, printable_ratio - (3.0 * replacement_ratio))
    # Medical/lab token presence gives a modest signal boost (max +0.08).
    med_hits = len(_MEDICAL_ANCHOR_RE.findall(stripped))
    med_bonus = min(med_hits * 0.02, 0.08)

    base_score = (
        0.30 * length_factor
        + 0.30 * cleanliness
        + 0.25 * min(alnum_ratio / 0.65, 1.0)
        + 0.15 * substantial_ratio
        + med_bonus
    )

    if mean_confidence is not None:
        clamped_conf = min(max(mean_confidence, 0.0), 1.0)
        score = 0.55 * min(base_score, 1.0) + 0.45 * clamped_conf
    else:
        score = min(base_score, 1.0)

    # Hard cap for extremely sparse or corrupted pages.
    if char_count < min_chars_readable or word_count < 3:
        score = min(score, 0.20)
    if replacement_ratio > 0.15:
        score = min(score, 0.20)

    score = round(min(max(score, 0.0), 1.0), 4)
    is_readable = score >= UNREADABLE_QUALITY_THRESHOLD and char_count >= min_chars_readable
    passes_native = (
        char_count >= NATIVE_PDF_MIN_CHARS_PER_PAGE
        and score >= NATIVE_PDF_QUALITY_THRESHOLD
        and replacement_ratio < 0.02
    )
    passes_ocr = is_readable and score >= OCR_QUALITY_THRESHOLD

    return PageQualityReport(
        char_count=char_count,
        word_count=word_count,
        printable_ratio=round(printable_ratio, 4),
        alnum_ratio=round(alnum_ratio, 4),
        replacement_ratio=round(replacement_ratio, 4),
        quality_score=score,
        is_readable=is_readable,
        passes_native_fast_path=passes_native,
        passes_ocr_threshold=passes_ocr,
    )
