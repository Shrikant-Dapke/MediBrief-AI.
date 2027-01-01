"""ReportIR schemas, NVIDIA NIM classification & extraction, and bbox provenance."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from medibrief.extract.schemas import (
    CertaintyStatus,
    ClinicalFinding,
    Comparator,
    LabFlag,
    LabResult,
    MedicationMention,
    ParsedReferenceRange,
    Recommendation,
    ReportIR,
    ReportType,
    SafetyFlags,
    SourceSpan,
    UrgencyLevel,
)

if TYPE_CHECKING:
    from medibrief.extract.classifier import (
        ClassificationOutcome,
        DocumentClassificationOutput,
        DocumentClassifier,
    )
    from medibrief.extract.extractor import (
        RawExtractedFinding,
        RawExtractedLabRow,
        RawExtractedMedication,
        RawExtractedRecommendation,
        RawExtractionOutput,
        ReportExtractionPipeline,
        StructuredReportExtractor,
    )
    from medibrief.extract.provenance import attach_report_provenance

_CLASSIFIER_EXPORTS = frozenset(
    {"ClassificationOutcome", "DocumentClassificationOutput", "DocumentClassifier"}
)
_EXTRACTOR_EXPORTS = frozenset(
    {
        "RawExtractedFinding",
        "RawExtractedLabRow",
        "RawExtractedMedication",
        "RawExtractedRecommendation",
        "RawExtractionOutput",
        "ReportExtractionPipeline",
        "StructuredReportExtractor",
    }
)


def __getattr__(name: str) -> Any:
    """Lazy-load pipeline/classifier/provenance exports to prevent import cycles."""
    if name in _CLASSIFIER_EXPORTS:
        from medibrief.extract import classifier

        return getattr(classifier, name)
    if name in _EXTRACTOR_EXPORTS:
        from medibrief.extract import extractor

        return getattr(extractor, name)
    if name == "attach_report_provenance":
        from medibrief.extract import provenance

        return provenance.attach_report_provenance
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CertaintyStatus",
    "ClassificationOutcome",
    "ClinicalFinding",
    "Comparator",
    "DocumentClassificationOutput",
    "DocumentClassifier",
    "LabFlag",
    "LabResult",
    "MedicationMention",
    "ParsedReferenceRange",
    "RawExtractedFinding",
    "RawExtractedLabRow",
    "RawExtractedMedication",
    "RawExtractedRecommendation",
    "RawExtractionOutput",
    "Recommendation",
    "ReportExtractionPipeline",
    "ReportIR",
    "ReportType",
    "SafetyFlags",
    "SourceSpan",
    "StructuredReportExtractor",
    "UrgencyLevel",
    "attach_report_provenance",
]
