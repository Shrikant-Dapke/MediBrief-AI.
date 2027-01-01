"""Deterministic Safe Fallback renderer (SAFE-08, zero LLM calls, 100% ReportIR faithful).

Used when:
1. The local 6-stage Verify-Before-Show gate rejects 2 consecutive NVIDIA NIM drafts.
2. NVIDIA NIM is unavailable or rate-limited.
3. Private/credentialed reports (`PRIVATE_REAL` / `CREDENTIALED`) require a strictly local
   non-LLM summary without sending any data to NVIDIA NIM cloud endpoints.
"""

from __future__ import annotations

from medibrief.extract.schemas import CertaintyStatus, ReportIR
from medibrief.generate.schemas import GeneratedExplanation, TurnPlan
from medibrief.retrieve.schemas import EvidenceStatus


def build_safe_fallback_explanation(
    *,
    plan: TurnPlan,
    report_ir: ReportIR | None,
    reason: str,
    privacy_blocked: bool = False,
) -> GeneratedExplanation:
    """Render a deterministic, zero-hallucination explanation with full source provenance."""
    lines: list[str] = []

    if privacy_blocked:
        lines.append(
            "> **Privacy Protection Notice:** This document is classified as "
            f"`{plan.data_class.value}` and is strictly blocked from cloud LLM inference. "
            "Below is a 100% local, deterministic summary built directly from verified report "
            "rules and local trusted medical reference sources."
        )
        lines.append("")
    else:
        lines.append(
            "> **Verified Safe Summary (SAFE-08 Fallback):** To guarantee numerical accuracy "
            "and clinical safety, Medibrief AI is displaying a verified structured summary "
            "directly from your report and local trusted medical references."
        )
        lines.append("")

    # 1. Deterministic Safety Banners (SAFE-02, SAFE-05, SAFE-07, conflicts/missing evidence).
    if plan.safety_banners:
        lines.append("### Important Safety & Evidence Notices")
        for banner in plan.safety_banners:
            lines.append(f"- {banner}")
        lines.append("")

    # 2. Patient-Specific Section (strictly traceable to ReportIR).
    if report_ir is not None:
        lines.append("### What Your Report Shows (Verified Report Findings)")
        if report_ir.lab_results:
            lines.append("| Test | Your Result | Printed Reference Range | Status | Source |")
            lines.append("|---|---|---|---|---|")
            for lab in report_ir.lab_results:
                name = lab.test_name_normalized or lab.test_name_raw
                val = f"{lab.raw_value} {lab.unit_raw}".strip() if lab.unit_raw else lab.raw_value
                ref = lab.ref_range_raw or "Not printed on report (NO_REFERENCE_RANGE)"
                status = lab.computed_flag.value
                if lab.ocr_mismatch_warning:
                    status = f"{status} (Verify original report flag)"
                page = lab.source_span.page_num if lab.source_span else 1
                lines.append(f"| {name} | {val} | {ref} | {status} | [Report p.{page}] |")
            lines.append("")

        if report_ir.findings:
            lines.append("**Narrative Findings on Report:**")
            for finding in report_ir.findings:
                page = finding.source_span.page_num if finding.source_span else 1
                if finding.status in {CertaintyStatus.POSSIBLE, CertaintyStatus.CONDITIONAL}:
                    hedge = finding.hedge_phrase or "possible / uncertain"
                    lines.append(
                        f"- **{finding.concept_raw}** — noted with uncertainty on the report "
                        f"(`{hedge}`; not a confirmed diagnosis) [Report p.{page}]."
                    )
                elif finding.status == CertaintyStatus.ABSENT:
                    neg = finding.negation_phrase or "not seen / absent"
                    lines.append(
                        f"- **{finding.concept_raw}** — reported as absent/negative (`{neg}`) "
                        f"[Report p.{page}]."
                    )
                else:
                    lines.append(f"- **{finding.concept_raw}** [Report p.{page}].")
            lines.append("")

        if report_ir.recommendations:
            lines.append("**Recommendations Printed on Report:**")
            for rec in report_ir.recommendations:
                page = rec.source_span.page_num if rec.source_span else 1
                lines.append(f"- {rec.text} ({rec.urgency.value}) [Report p.{page}].")
            lines.append("")

    # 3. General Educational Section (strictly separated from patient findings, SAFE-06).
    lines.append("### General Medical Context (Educational Only)")
    any_educational = False
    for concept_key, bundle in plan.educational_bundles.items():
        if bundle.status == EvidenceStatus.MISSING or not bundle.passages:
            lines.append(
                f"- **{concept_key}:** No matching trusted local reference passage was available "
                "for this concept."
            )
            any_educational = True
            continue

        top = bundle.passages[0]
        excerpt = top.passage_text.replace("\n", " ").strip()
        if len(excerpt) > 360:
            excerpt = excerpt[:357].rsplit(" ", 1)[0] + "..."
        date_str = top.published_or_updated_date or "Date not provided by source API"
        url_str = f" ({top.source_url})" if top.source_url else ""
        lines.append(
            f"- **{top.title}** — {excerpt} "
            f"*Source: {top.publisher}, {date_str}{url_str} `[SRC:{top.chunk_id}]`.*"
        )
        if bundle.conflicts:
            lines.append(
                "  - *Note on source differences:* Retrieved educational references differ "
                "slightly; always rely on the reference range printed on your report and your "
                "clinician's interpretation."
            )
        any_educational = True

    if not any_educational:
        lines.append(
            "- No general educational passages were retrieved for this query."
        )
    lines.append("")

    # 4. Doctor Discussion Questions & Educational Disclaimer.
    lines.append("### Questions to Discuss with Your Doctor")
    for q in plan.doctor_questions:
        lines.append(f"- {q}")
    lines.append("")
    lines.append(
        "*Educational Notice: General medical information above is for educational context only "
        "and cannot override your report's printed values or replace review by a qualified "
        "healthcare provider.*"
    )

    return GeneratedExplanation(
        markdown_text="\n".join(lines),
        provenance_records=list(plan.provenance_records),
        provider_used=None,
        model_used=None,
        from_cache=False,
        used_fallback=True,
        fallback_reason=reason,
        latency_ms=0,
    )
