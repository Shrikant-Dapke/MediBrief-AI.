"""Bounding-box and page-number provenance matcher linking ReportIR items to IngestedDocument."""

from __future__ import annotations

import re

from medibrief.extract.schemas import (
    ClinicalFinding,
    LabResult,
    MedicationMention,
    Recommendation,
    ReportIR,
    SourceSpan,
)
from medibrief.ingest.schemas import BBox, IngestedDocument, IngestedPage

_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    cleaned = (
        text.replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .lower()
    )
    return _WS_RE.sub(" ", cleaned).strip()


def _union_bboxes(bboxes: list[BBox]) -> BBox | None:
    if not bboxes:
        return None
    return BBox(
        x0=min(b.x0 for b in bboxes),
        y0=min(b.y0 for b in bboxes),
        x1=max(b.x1 for b in bboxes),
        y1=max(b.y1 for b in bboxes),
    )


def _find_lab_span(lab: LabResult, pages: list[IngestedPage]) -> SourceSpan | None:
    """Locate the page and bounding box covering a lab row's name and value."""
    name_norm = _norm(lab.test_name_raw)
    val_norm = _norm(lab.raw_value)
    name_tokens = [tok for tok in re.findall(r"[a-z0-9]+", name_norm) if len(tok) >= 2]

    # Pass 1: Structured table rows (Docling TableFormer preserves row cell bboxes).
    for page in pages:
        for table in page.tables:
            for r_idx, row in enumerate(table.rows):
                row_text = _norm(" ".join(row))
                if not row_text:
                    continue
                name_hit = (name_norm and name_norm in row_text) or (
                    bool(name_tokens) and all(tok in row_text for tok in name_tokens[:2])
                )
                val_hit = bool(val_norm) and val_norm in row_text
                if name_hit and val_hit:
                    row_bboxes = [
                        c.bbox
                        for c in table.cells
                        if c.row_idx == r_idx and c.bbox is not None
                    ]
                    bbox = _union_bboxes(row_bboxes) or table.bbox
                    return SourceSpan(
                        page_num=page.page_num,
                        bbox=bbox,
                        text_excerpt=" | ".join(cell for cell in row if cell.strip())[:240],
                        confidence=min(max(page.quality_score, 0.5), 1.0),
                    )

    # Pass 2: TextBlocks on the same horizontal band (pypdfium2 / PaddleOCR blocks).
    for page in pages:
        name_blocks = [
            b
            for b in page.blocks
            if (name_norm and name_norm in _norm(b.text))
            or (bool(name_tokens) and all(tok in _norm(b.text) for tok in name_tokens[:2]))
        ]
        if not name_blocks:
            # Relax to strongest primary analyte token (e.g., "sgpt", "potassium", "hba1c").
            primary = max(name_tokens, key=len, default="")
            if len(primary) >= 3:
                name_blocks = [b for b in page.blocks if primary in _norm(b.text)]

        if not name_blocks:
            continue

        anchor = name_blocks[0]
        anchor_y = (anchor.bbox.y0 + anchor.bbox.y1) / 2.0

        # Collect value/unit/range blocks on the same row band (within 2.5% page height).
        row_blocks = [
            b
            for b in page.blocks
            if abs(((b.bbox.y0 + b.bbox.y1) / 2.0) - anchor_y) <= 0.025
        ]
        row_blocks.sort(key=lambda b: b.bbox.x0)
        matched_bboxes = [b.bbox for b in row_blocks] or [anchor.bbox]
        excerpt = " | ".join(b.text.strip() for b in row_blocks if b.text.strip())[:240]
        conf = (
            round(sum(b.confidence for b in row_blocks) / len(row_blocks), 4)
            if row_blocks
            else anchor.confidence
        )
        return SourceSpan(
            page_num=page.page_num,
            bbox=_union_bboxes(matched_bboxes),
            text_excerpt=excerpt or anchor.text[:240],
            confidence=conf,
        )

    return None


def _find_text_span(phrase: str, pages: list[IngestedPage]) -> SourceSpan | None:
    """Locate the page and bounding box of a narrative clinical phrase or recommendation."""
    target = _norm(phrase)
    if not target:
        return None
    words = [w for w in re.findall(r"[a-z0-9]+", target) if len(w) >= 3]

    for page in pages:
        matched_blocks = [b for b in page.blocks if target in _norm(b.text)]
        if not matched_blocks and words:
            # Match blocks containing the key content words (handles line-wrapped sentences).
            key_words = words[:4]
            min_hits = min(2, len(key_words))
            matched_blocks = [
                b
                for b in page.blocks
                if sum(1 for w in key_words if w in _norm(b.text)) >= min_hits
            ]
        if matched_blocks:
            matched_blocks.sort(key=lambda b: (round(b.bbox.y0, 2), b.bbox.x0))
            top_blocks = matched_blocks[:3]
            excerpt = " ".join(b.text.strip() for b in top_blocks)[:240]
            conf = round(sum(b.confidence for b in top_blocks) / len(top_blocks), 4)
            return SourceSpan(
                page_num=page.page_num,
                bbox=_union_bboxes([b.bbox for b in top_blocks]),
                text_excerpt=excerpt,
                confidence=conf,
            )

        # Page-level fallback when phrase spans multiple blocks or markdown export.
        if target in _norm(page.text):
            return SourceSpan(
                page_num=page.page_num,
                bbox=None,
                text_excerpt=phrase[:240],
                confidence=page.quality_score,
            )
    return None


def attach_report_provenance(report: ReportIR, doc: IngestedDocument) -> ReportIR:
    """Attach page numbers and normalized bounding boxes from IngestedDocument onto ReportIR."""
    pages = doc.pages
    if not pages:
        return report

    new_labs: list[LabResult] = []
    for lab in report.lab_results:
        span = lab.source_span or _find_lab_span(lab, pages)
        new_labs.append(lab.model_copy(update={"source_span": span}))

    new_findings: list[ClinicalFinding] = []
    for finding in report.findings:
        query = (
            f"{finding.hedge_phrase} {finding.concept_raw}".strip()
            if finding.hedge_phrase
            else finding.concept_raw
        )
        span = (
            finding.source_span
            or _find_text_span(finding.concept_raw, pages)
            or _find_text_span(query, pages)
        )
        new_findings.append(finding.model_copy(update={"source_span": span}))

    new_recs: list[Recommendation] = []
    for rec in report.recommendations:
        span = rec.source_span or _find_text_span(rec.text, pages)
        new_recs.append(rec.model_copy(update={"source_span": span}))

    new_meds: list[MedicationMention] = []
    for med in report.medications:
        span = med.source_span or _find_text_span(med.name, pages)
        new_meds.append(med.model_copy(update={"source_span": span}))

    return report.model_copy(
        update={
            "lab_results": new_labs,
            "findings": new_findings,
            "recommendations": new_recs,
            "medications": new_meds,
        }
    )
