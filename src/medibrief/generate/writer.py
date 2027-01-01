"""NVIDIA NIM Grounded Explanation Writer (SYNTHETIC / PUBLIC ONLY via LLMRouter).

Generates clear, patient-friendly Markdown explanations strictly grounded in:
1. Authoritative deterministic `ReportIR` values, printed ranges, flags, and hedges.
2. Pre-computed `TurnPlan` required checklist and safety banners.
3. Cited local general-educational `ConceptGroundingBundle` passages (`[SRC:chunk_id]`).

Privacy Invariant:
- Strictly routes through `LLMRouter` (`Gate 1`) -> `NvidiaNimProvider` (`Gate 2`) using
  `ModelRole.WRITER` (`nvidia/nemotron-3-ultra-550b-a55b` per DEC-021).
- `PRIVATE_REAL` and `CREDENTIALED` data NEVER reach NVIDIA NIM (raises
  `PrivacyViolationError` with zero outbound HTTP calls).
"""

from __future__ import annotations

import json
import time

from medibrief.extract.schemas import ReportIR
from medibrief.generate.schemas import GeneratedExplanation, TurnPlan
from medibrief.llm.router import LLMRouter
from medibrief.llm.types import ChatMessage, LLMRequest, ModelRole
from medibrief.privacy.data_class import DataClass
from medibrief.retrieve.schemas import EvidenceStatus

WRITER_SYSTEM_PROMPT = (
    "You are Medibrief AI, a careful, plain-language medical report explanation assistant.\n\n"
    "NON-NEGOTIABLE RULES:\n"
    "1. NEVER diagnose a condition, predict prognosis, prescribe medication, or tell the "
    "reader to start, stop, or change a dose.\n"
    "2. NEVER invent missing lab values, missing printed reference ranges, or unsupported "
    "medical facts.\n"
    "3. Preserve deterministic clinical-rule precedence: ALWAYS reproduce the exact values, "
    "units, printed reference ranges, and computed status flags from the verified ReportIR. "
    "If a test has NO_REFERENCE_RANGE, state clearly that no reference range was printed on "
    "the report and do NOT substitute a textbook range as the report's range.\n"
    "4. Preserve uncertainty and hedging verbatim: if a finding is hedged (e.g., 'cannot "
    "exclude', 'possible', 'may suggest'), keep it explicitly uncertain and NEVER state it "
    "as a confirmed diagnosis.\n"
    "5. Clearly separate patient-specific findings from general educational information using "
    "these exact headings:\n"
    "   - `### What Your Report Shows` (one concise bullet per lab/finding with value, printed "
    "range, status, and `[Report p.X]`)\n"
    "   - `### General Medical Context (Educational)` (paraphrase ONLY the provided local "
    "knowledge excerpts with `[SRC:<chunk_id>]`; do NOT add uncited textbook cause lists; "
    "explicitly note any missing, conflicting, low-confidence, or outdated sources)\n"
    "   - `### Questions to Discuss with Your Doctor`\n"
    "6. For any CRITICAL value or OCR discrepancy listed in the TurnPlan safety banners, "
    "display a calm, prominent prompt-review / verification notice near the top (do NOT copy "
    "internal policy IDs like SAFE-05 into prose).\n"
    "7. Write in short, simple sentences (10-14 words, plain everyday words, targeting a "
    "6th-to-8th grade reading level, FKGL <= 8.0).\n"
    "8. End with a short one-sentence educational disclaimer."
)


def _serialize_grounding_for_prompt(plan: TurnPlan, report_ir: ReportIR | None) -> str:
    payload: dict[str, object] = {
        "intent": plan.intent.value,
        "user_message": plan.user_message,
        "safety_banners": plan.safety_banners,
        "required_checklist": [
            {
                "category": item.category,
                "label": item.label,
                "report_fact": item.report_fact_summary,
                "page_num": item.page_num,
            }
            for item in plan.required_items
        ],
        "normal_or_optional_items": [
            {
                "label": item.label,
                "report_fact": item.report_fact_summary,
                "page_num": item.page_num,
            }
            for item in plan.optional_items
        ],
        "hedged_findings_must_stay_uncertain": plan.hedged_findings_to_preserve,
        "suggested_doctor_questions": plan.doctor_questions,
    }

    if report_ir is not None:
        payload["report_summary"] = {
            "report_type": report_ir.report_type.value,
            "patient_age_years": report_ir.patient_age_years,
            "patient_sex": report_ir.patient_sex,
            "recommendations": [r.text for r in report_ir.recommendations],
            "medications_mentioned": [m.name for m in report_ir.medications],
        }

    edu_entries: list[dict[str, object]] = []
    for concept_key, bundle in plan.educational_bundles.items():
        if bundle.status == EvidenceStatus.MISSING or not bundle.passages:
            edu_entries.append(
                {
                    "concept_key": concept_key,
                    "evidence_status": "missing",
                    "note": (
                        "No trusted local medical KB passage matched; do not fabricate details."
                    ),
                }
            )
            continue
        passages_out = []
        for p in bundle.passages[:2]:
            excerpt = p.passage_text.strip()
            if len(excerpt) > 480:
                excerpt = excerpt[:477].rsplit(" ", 1)[0] + "..."
            passages_out.append(
                {
                    "citation_tag": f"[SRC:{p.chunk_id}]",
                    "title": p.title,
                    "publisher": p.publisher,
                    "source_url": p.source_url,
                    "date": p.published_or_updated_date or "not_provided",
                    "is_outdated": p.is_outdated,
                    "excerpt": excerpt,
                }
            )
        edu_entries.append(
            {
                "concept_key": concept_key,
                "evidence_status": bundle.status.value,
                "conflicts": [c.detail for c in bundle.conflicts],
                "warnings": bundle.warnings,
                "passages": passages_out,
            }
        )
    payload["general_educational_knowledge"] = edu_entries
    return json.dumps(payload, indent=2)


class GroundedExplanationWriter:
    """Invokes NVIDIA NIM (`ModelRole.WRITER`) with strict grounding and privacy gating."""

    def __init__(
        self,
        router: LLMRouter,
        *,
        max_tokens: int = 4096,
        temperature: float = 0.1,
    ) -> None:
        self._router = router
        self._max_tokens = max_tokens
        self._temperature = temperature

    def generate_draft(
        self,
        *,
        plan: TurnPlan,
        report_ir: ReportIR | None,
        retry_feedback: list[str] | None = None,
        attempt: int = 1,
    ) -> GeneratedExplanation:
        """Generate a grounded Markdown explanation via NVIDIA NIM (SYNTHETIC/PUBLIC only)."""
        t0 = time.perf_counter()
        grounding_json = _serialize_grounding_for_prompt(plan, report_ir)

        user_parts = [
            f"User request: {plan.user_message or 'Explain my medical report in simple language.'}",
            "",
            "Grounded TurnPlan, Verified ReportIR Facts, and Local Educational Passages (JSON):",
            grounding_json,
        ]
        if retry_feedback:
            feedback_bullets = "\n".join(f"- {fb}" for fb in retry_feedback)
            user_parts.extend(
                [
                    "",
                    f"PREVIOUS DRAFT FAILED VERIFICATION (Attempt {attempt}). "
                    "Fix EVERY issue below without altering any verified ReportIR values:",
                    feedback_bullets,
                ]
            )

        context_classes: list[DataClass] = [plan.data_class]
        if report_ir is not None:
            context_classes.append(report_ir.data_class)

        is_private = any(
            dc in {DataClass.PRIVATE_REAL, DataClass.CREDENTIALED} for dc in context_classes
        )

        request = LLMRequest(
            messages=[
                ChatMessage(role="system", content=WRITER_SYSTEM_PROMPT),
                ChatMessage(role="user", content="\n".join(user_parts)),
            ],
            role=ModelRole.WRITER,
            data_class=plan.data_class,
            context_data_classes=context_classes,
            contains_private_context=is_private,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            # Disable cache on retry attempts so revised drafts reflect verifier feedback.
            use_cache=(attempt == 1),
        )

        response = self._router.generate(request)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        return GeneratedExplanation(
            markdown_text=response.content.strip(),
            provenance_records=list(plan.provenance_records),
            provider_used=response.provider.value,
            model_used=response.model,
            from_cache=response.from_cache,
            used_fallback=False,
            fallback_reason=None,
            latency_ms=elapsed_ms,
        )
