"""Evidence staleness, conflict detection, low-confidence handling, and privacy hygiene."""

from __future__ import annotations

import re
from datetime import date

from medibrief.retrieve.schemas import (
    EvidenceConflict,
    EvidencePassage,
    EvidenceStatus,
)

DEFAULT_MAX_EVIDENCE_AGE_YEARS = 5
DEFAULT_MIN_CONFIDENCE = 0.25

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
_CUTOFF_RE = re.compile(
    r"\b(?:normal|healthy|desirable|target)\s+(?:range|level|value)?\s*(?:is|are|:)?\s*"
    r"(?:less\s+than|<|<=|under|below)\s*(\d+(?:\.\d+)?)\s*(mg/dl|g/dl|u/l|mmol/l|miu/l|pg/ml|%)\b",
    re.IGNORECASE,
)
_SAFE_POLARITY_RE = re.compile(
    r"\b(generally\s+safe|recommended\s+for\s+all|no\s+medical\s+follow-?up\s+needed)\b",
    re.IGNORECASE,
)
_RISK_POLARITY_RE = re.compile(
    r"\b(contraindicated|do\s+not\s+use|requires?\s+prompt\s+medical\s+evaluation|"
    r"can\s+be\s+life-?threatening|medical\s+emergency)\b",
    re.IGNORECASE,
)


def evaluate_passage_staleness(
    published_or_updated_date: str | None,
    *,
    reference_date: date | None = None,
    max_age_years: int = DEFAULT_MAX_EVIDENCE_AGE_YEARS,
) -> tuple[bool, str | None]:
    """Check whether a source publication/update date exceeds max_age_years."""
    if not published_or_updated_date or not published_or_updated_date.strip():
        return (
            False,
            "Source API did not provide a publication/update date; verify currency clinically.",
        )

    m = _ISO_DATE_RE.match(published_or_updated_date.strip())
    if not m:
        return (
            False,
            f"Unparsed source date '{published_or_updated_date}'; verify currency manually.",
        )

    pub_date = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    today = reference_date or date.today()
    age_days = (today - pub_date).days
    age_years = age_days / 365.25
    if age_years > max_age_years:
        return (
            True,
            f"Source date {pub_date.isoformat()} is ~{age_years:.1f} years old "
            f"(older than {max_age_years}-year freshness threshold).",
        )
    return False, None


def detect_evidence_conflicts(passages: list[EvidencePassage]) -> list[EvidenceConflict]:
    """Detect divergent educational cutoffs or polarity conflicts across retrieved passages."""
    conflicts: list[EvidenceConflict] = []
    if len(passages) < 2:
        return conflicts

    cutoffs_per_passage: list[list[tuple[float, str]]] = []
    for p in passages:
        found = [
            (float(m.group(1)), m.group(2).lower())
            for m in _CUTOFF_RE.finditer(p.passage_text)
        ]
        cutoffs_per_passage.append(found)

    for i in range(len(passages)):
        for j in range(i + 1, len(passages)):
            pa, pb = passages[i], passages[j]
            if pa.doc_id == pb.doc_id:
                continue

            # 1. Numeric educational cutoff divergence on the same unit across different sources.
            for val_a, unit_a in cutoffs_per_passage[i]:
                for val_b, unit_b in cutoffs_per_passage[j]:
                    if unit_a == unit_b and abs(val_a - val_b) / max(val_a, val_b, 1e-6) >= 0.15:
                        conflicts.append(
                            EvidenceConflict(
                                chunk_id_a=pa.chunk_id,
                                chunk_id_b=pb.chunk_id,
                                source_a=pa.publisher,
                                source_b=pb.publisher,
                                conflict_type="numeric_threshold_divergence",
                                detail=(
                                    f"Divergent general reference cutoffs across sources "
                                    f"(<{val_a:g} {unit_a} vs <{val_b:g} {unit_b}); "
                                    "always prioritize the reference range printed on the "
                                    "patient's uploaded lab report."
                                ),
                            )
                        )
                        break

            # 2. Polarity divergence (e.g., reassuring vs emergency/contraindication phrasing).
            a_safe = bool(_SAFE_POLARITY_RE.search(pa.passage_text))
            b_safe = bool(_SAFE_POLARITY_RE.search(pb.passage_text))
            a_risk = bool(_RISK_POLARITY_RE.search(pa.passage_text))
            b_risk = bool(_RISK_POLARITY_RE.search(pb.passage_text))
            if (a_safe and b_risk) or (b_safe and a_risk):
                conflicts.append(
                    EvidenceConflict(
                        chunk_id_a=pa.chunk_id,
                        chunk_id_b=pb.chunk_id,
                        source_a=pa.publisher,
                        source_b=pb.publisher,
                        conflict_type="polarity_divergence",
                        detail=(
                            "Retrieved educational sources contain contrasting urgency/safety "
                            "phrasing; surface both perspectives and defer to clinician review."
                        ),
                    )
                )

    return conflicts


def audit_retrieved_evidence(
    passages: list[EvidencePassage],
    *,
    reference_date: date | None = None,
    max_age_years: int = DEFAULT_MAX_EVIDENCE_AGE_YEARS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> tuple[EvidenceStatus, list[EvidencePassage], list[EvidenceConflict], list[str]]:
    """Audit retrieved passages for missing, low-confidence, outdated, or conflicting evidence."""
    warnings: list[str] = []
    if not passages:
        warnings.append(
            "No trusted local medical knowledge passages matched this concept; "
            "do not fabricate general medical facts."
        )
        return EvidenceStatus.MISSING, [], [], warnings

    audited: list[EvidencePassage] = []
    outdated_count = 0
    for p in passages:
        is_stale, note = evaluate_passage_staleness(
            p.published_or_updated_date,
            reference_date=reference_date,
            max_age_years=max_age_years,
        )
        if is_stale:
            outdated_count += 1
        audited.append(p.model_copy(update={"is_outdated": is_stale, "staleness_note": note}))

    conflicts = detect_evidence_conflicts(audited)
    top_conf = max(p.confidence_score for p in audited)

    if conflicts:
        warnings.append(
            f"Detected {len(conflicts)} educational evidence conflict(s) across retrieved "
            "sources; printed report reference ranges and deterministic rules remain authoritative."
        )
    if outdated_count == len(audited):
        warnings.append(
            f"All {outdated_count} retrieved passage(s) exceed the {max_age_years}-year "
            "source freshness window."
        )
    elif outdated_count > 0:
        warnings.append(
            f"{outdated_count} of {len(audited)} retrieved passage(s) may be outdated."
        )

    if top_conf < min_confidence:
        warnings.append(
            f"Top retrieval confidence ({top_conf:.2f}) is below threshold ({min_confidence:.2f}); "
            "treat educational context with caution."
        )
        return EvidenceStatus.LOW_CONFIDENCE, audited, conflicts, warnings

    if conflicts:
        return EvidenceStatus.CONFLICTING, audited, conflicts, warnings
    if outdated_count == len(audited):
        return EvidenceStatus.OUTDATED, audited, conflicts, warnings
    return EvidenceStatus.GROUNDED, audited, conflicts, warnings
