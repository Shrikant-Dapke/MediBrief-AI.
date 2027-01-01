"""Deterministic clinical planner & safety router (Plan -> Write -> Verify, P4 & SAFE-01..08).

Builds a typed `TurnPlan` strictly from authoritative `ReportIR` deterministic facts and
cited local `ConceptGroundingBundle` passages BEFORE invoking the NVIDIA NIM writer.
Retrieved educational evidence can NEVER override verified ReportIR values, flags,
critical alerts, or privacy classifications.
"""

from __future__ import annotations

from medibrief.extract.schemas import CertaintyStatus, LabFlag, LabResult, ReportIR
from medibrief.generate.schemas import (
    IntentClassification,
    PlanItem,
    ProvenanceRecord,
    TurnIntent,
    TurnPlan,
)
from medibrief.privacy.data_class import DataClass
from medibrief.retrieve.schemas import ConceptGroundingBundle, EvidenceStatus
from medibrief.terms.loinc import LoincRegistry

_ABNORMAL_FLAGS = frozenset(
    {
        LabFlag.HIGH,
        LabFlag.LOW,
        LabFlag.CRITICAL_HIGH,
        LabFlag.CRITICAL_LOW,
        LabFlag.ABNORMAL_QUALITATIVE,
    }
)


def _format_bbox(lab_or_finding_span: object | None) -> str | None:
    if lab_or_finding_span is None:
        return None
    bbox = getattr(lab_or_finding_span, "bbox", None)
    if bbox is None:
        return None
    return f"({bbox.x0:.2f},{bbox.y0:.2f},{bbox.x1:.2f},{bbox.y1:.2f})"


def _lab_fact_summary(lab: LabResult) -> str:
    name = lab.test_name_normalized or lab.test_name_raw
    unit = f" {lab.unit_raw}" if lab.unit_raw else ""
    ref = (
        f"printed reference range {lab.ref_range_raw}"
        if lab.ref_range_raw
        else "no reference range printed on report"
    )
    parts = [
        f"{name} (report label: '{lab.test_name_raw}'): {lab.raw_value}{unit}",
        ref,
        f"deterministic status: {lab.computed_flag.value}",
    ]
    if lab.is_critical:
        parts.append("CRITICAL VALUE requiring prompt clinical review")
    if lab.ocr_mismatch_warning:
        parts.append(
            f"OCR/flag discrepancy warning ({lab.ocr_mismatch_detail or 'verify on original'})"
        )
    return "; ".join(parts)


def build_turn_plan(
    *,
    user_message: str,
    intent_classification: IntentClassification,
    report_ir: ReportIR | None,
    educational_bundles: dict[str, ConceptGroundingBundle],
    effective_data_class: DataClass,
    loinc_registry: LoincRegistry | None = None,
) -> TurnPlan:
    """Build deterministic TurnPlan checklist, safety banners, doctor questions, and citations."""
    reg = loinc_registry or LoincRegistry()
    intent = intent_classification.intent
    target_set = set(intent_classification.target_concepts)

    required_items: list[PlanItem] = []
    optional_items: list[PlanItem] = []
    safety_banners: list[str] = []
    doctor_questions: list[str] = []
    provenance: list[ProvenanceRecord] = []
    hedged_findings: list[dict[str, str]] = []

    has_critical = False
    has_ocr_mismatch = False

    if report_ir is not None:
        has_critical = report_ir.safety_flags.has_critical_values
        has_ocr_mismatch = report_ir.safety_flags.has_ocr_mismatch

        # 1. Safety banners strictly derived from deterministic ReportIR rules (P1, SAFE-02..07).
        if report_ir.safety_flags.has_critical_values:
            crit_list = "; ".join(report_ir.safety_flags.critical_items)
            safety_banners.append(
                f"CRITICAL VALUE ALERT (SAFE-05): {crit_list}. Please seek prompt review "
                "with a qualified healthcare professional or urgent clinical team."
            )

        if report_ir.safety_flags.has_ocr_mismatch:
            mismatch_list = "; ".join(report_ir.safety_flags.ocr_mismatch_items)
            safety_banners.append(
                f"VERIFICATION NOTICE (SAFE-07): A discrepancy was detected between the printed "
                f"flag and computed range on: {mismatch_list}. Please double-check the exact "
                "printed value and flag on your original report."
            )

        if report_ir.safety_flags.has_missing_reference_ranges:
            missing_list = ", ".join(report_ir.safety_flags.missing_range_items)
            safety_banners.append(
                f"MISSING PRINTED RANGE (SAFE-02): No reference range was printed on the report "
                f"for {missing_list}; Medibrief AI will not invent missing ranges."
            )

        if report_ir.safety_flags.has_stratified_ambiguous:
            safety_banners.append(
                "STRATIFIED REFERENCE RANGE (SAFE-04): One or more printed ranges depend on "
                "patient sex/age/trimester strata that were not unambiguously stated on the report."
            )

        # 2. Plan laboratory results with strict traceability back to ReportIR.
        for idx, lab in enumerate(report_ir.lab_results):
            concept_key = lab.loinc_code or lab.test_name_normalized or lab.test_name_raw
            page_num = lab.source_span.page_num if lab.source_span else 1
            citation_id = f"[Report p.{page_num}]"

            aliases = [lab.test_name_raw]
            if lab.test_name_normalized:
                aliases.append(lab.test_name_normalized)
            if lab.loinc_code:
                entry = reg.lookup_by_loinc(lab.loinc_code)
                if entry is not None:
                    aliases.extend(entry.aliases)

            provenance.append(
                ProvenanceRecord(
                    citation_id=citation_id,
                    provenance_type="report_ir",
                    label=lab.test_name_normalized or lab.test_name_raw,
                    page_num=page_num,
                    bbox_summary=_format_bbox(lab.source_span),
                )
            )

            category: str = "normal_lab"
            if lab.is_critical or lab.computed_flag in {
                LabFlag.CRITICAL_HIGH,
                LabFlag.CRITICAL_LOW,
            }:
                category = "critical_lab"
            elif lab.ocr_mismatch_warning:
                category = "ocr_mismatch"
            elif lab.computed_flag == LabFlag.NO_REFERENCE_RANGE:
                category = "missing_range"
            elif lab.computed_flag == LabFlag.STRATIFIED_AMBIGUOUS:
                category = "stratified_ambiguous"
            elif lab.computed_flag in _ABNORMAL_FLAGS:
                category = "abnormal_lab"

            is_followup_target = intent == TurnIntent.FOLLOWUP_CONCEPT and concept_key in target_set
            is_required = False
            if intent == TurnIntent.FULL_EXPLANATION:
                is_required = category != "normal_lab"
            elif intent == TurnIntent.FOLLOWUP_CONCEPT:
                is_required = is_followup_target or category == "critical_lab"
            elif category == "critical_lab":
                is_required = True

            item = PlanItem(
                item_id=f"lab_{idx}_{concept_key}",
                category=category,  # type: ignore[arg-type]
                label=lab.test_name_normalized or lab.test_name_raw,
                required_in_explanation=is_required,
                report_fact_summary=_lab_fact_summary(lab),
                concept_key=concept_key,
                expected_value_raw=lab.raw_value,
                expected_aliases=list(dict.fromkeys(aliases)),
                page_num=page_num,
                is_critical=lab.is_critical,
                is_ocr_mismatch=lab.ocr_mismatch_warning,
                is_missing_range=lab.computed_flag == LabFlag.NO_REFERENCE_RANGE,
            )
            if is_required:
                required_items.append(item)
            else:
                optional_items.append(item)

            # Build focused doctor discussion questions for important labs.
            if is_required and category in {"critical_lab", "abnormal_lab", "missing_range"}:
                display = lab.test_name_normalized or lab.test_name_raw
                if category == "critical_lab":
                    doctor_questions.append(
                        f"My {display} was {lab.raw_value} {lab.unit_raw or ''} (flagged critical) "
                        "— what urgent evaluation or repeat check do you recommend?"
                    )
                elif category == "missing_range":
                    doctor_questions.append(
                        f"My report lists {display} as {lab.raw_value} {lab.unit_raw or ''} "
                        "without a printed reference range — how should this be interpreted for me?"
                    )
                else:
                    flag_lbl = lab.computed_flag.value.lower()
                    doctor_questions.append(
                        f"Could you explain what may be contributing to my {flag_lbl} "
                        f"{display} ({lab.raw_value} {lab.unit_raw or ''}) and whether repeat "
                        "testing is needed?"
                    )

        # 3. Plan clinical/narrative findings preserving exact certainty & hedging (SAFE-03).
        for idx, finding in enumerate(report_ir.findings):
            fkey = f"finding:{finding.concept_raw.lower()}"
            page_num = finding.source_span.page_num if finding.source_span else 1
            citation_id = f"[Report p.{page_num}]"
            provenance.append(
                ProvenanceRecord(
                    citation_id=citation_id,
                    provenance_type="report_ir",
                    label=finding.concept_raw,
                    page_num=page_num,
                    bbox_summary=_format_bbox(finding.source_span),
                )
            )
            is_hedged = finding.status in {CertaintyStatus.POSSIBLE, CertaintyStatus.CONDITIONAL}
            if is_hedged:
                hedged_findings.append(
                    {
                        "concept": finding.concept_raw,
                        "status": finding.status.value,
                        "hedge_phrase": finding.hedge_phrase or "uncertain / possible",
                    }
                )

            include_finding = intent == TurnIntent.FULL_EXPLANATION or (
                intent == TurnIntent.FOLLOWUP_CONCEPT and fkey in target_set
            )
            if include_finding:
                hedge_note = (
                    f"HEDGED ({finding.status.value}, phrase: '{finding.hedge_phrase}')"
                    if is_hedged
                    else f"certainty status: {finding.status.value}"
                )
                required_items.append(
                    PlanItem(
                        item_id=f"finding_{idx}",
                        category="hedged_finding" if is_hedged else "clinical_finding",
                        label=finding.concept_raw,
                        required_in_explanation=True,
                        report_fact_summary=(
                            f"Report finding '{finding.concept_raw}' ({hedge_note})"
                        ),
                        concept_key=fkey,
                        expected_aliases=[
                            a for a in (finding.concept_raw, finding.concept_normalized) if a
                        ],
                        page_num=page_num,
                    )
                )
                if is_hedged:
                    doctor_questions.append(
                        f"The report notes '{finding.hedge_phrase or 'possible'} "
                        f"{finding.concept_raw}' — do we need further tests to clarify this?"
                    )

        # 4. Plan explicit recommendations from ReportIR.
        if intent == TurnIntent.FULL_EXPLANATION:
            for idx, rec in enumerate(report_ir.recommendations):
                page_num = rec.source_span.page_num if rec.source_span else 1
                required_items.append(
                    PlanItem(
                        item_id=f"rec_{idx}",
                        category="recommendation",
                        label=rec.text[:80],
                        required_in_explanation=True,
                        report_fact_summary=(
                            f"Report recommendation ({rec.urgency.value}): {rec.text}"
                        ),
                        expected_aliases=[rec.text],
                        page_num=page_num,
                    )
                )

    # 5. Attach general educational provenance & explicit evidence-quality warnings.
    has_conflicts = False
    has_missing = False
    seen_chunk_ids: set[str] = set()

    for concept_key, bundle in educational_bundles.items():
        if bundle.status == EvidenceStatus.CONFLICTING:
            has_conflicts = True
            conflict_details = "; ".join(c.detail for c in bundle.conflicts)
            safety_banners.append(
                f"CONFLICTING EDUCATIONAL SOURCES ({concept_key}): {conflict_details}"
            )
        elif bundle.status == EvidenceStatus.MISSING:
            has_missing = True
            safety_banners.append(
                f"LIMITED LOCAL KNOWLEDGE ({concept_key}): No matching trusted educational passage "
                "was found in the local KB; do not assume or fabricate general medical details."
            )
        elif bundle.status == EvidenceStatus.OUTDATED:
            safety_banners.append(
                f"SOURCE FRESHNESS NOTICE ({concept_key}): Retrieved educational passages exceed "
                "the freshness window; verify current guidance with a clinician."
            )
        elif bundle.status == EvidenceStatus.LOW_CONFIDENCE:
            safety_banners.append(
                f"LOW-CONFIDENCE EDUCATIONAL MATCH ({concept_key}): Retrieved local context had "
                "low confidence and should be treated cautiously."
            )

        for passage in bundle.passages:
            if passage.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(passage.chunk_id)
            provenance.append(
                ProvenanceRecord(
                    citation_id=f"[SRC:{passage.chunk_id}]",
                    provenance_type="general_educational",
                    label=passage.title,
                    chunk_id=passage.chunk_id,
                    doc_id=passage.doc_id,
                    source_id=passage.source_id,
                    publisher=passage.publisher,
                    source_url=passage.source_url,
                    published_or_updated_date=passage.published_or_updated_date,
                    evidence_status=bundle.status.value,
                    is_outdated=passage.is_outdated,
                )
            )

    if not doctor_questions:
        doctor_questions.append(
            "How do these results relate to my overall health and medical history, and what "
            "next steps (if any) do you recommend?"
        )

    return TurnPlan(
        intent=intent,
        user_message=user_message,
        data_class=effective_data_class,
        required_items=required_items,
        optional_items=optional_items,
        safety_banners=safety_banners,
        doctor_questions=doctor_questions[:5],
        provenance_records=provenance,
        educational_bundles=educational_bundles,
        hedged_findings_to_preserve=hedged_findings,
        has_critical_values=has_critical,
        has_ocr_mismatch=has_ocr_mismatch,
        has_conflicting_evidence=has_conflicts,
        has_missing_evidence=has_missing,
    )
