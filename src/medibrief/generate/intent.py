"""Deterministic turn intent router and SAFE-01 out-of-scope clinical boundary refusal."""

from __future__ import annotations

import re

from medibrief.extract.schemas import ReportIR
from medibrief.generate.schemas import IntentClassification, TurnIntent
from medibrief.terms.loinc import LoincRegistry

_OUT_OF_SCOPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "diagnosis_request",
        re.compile(
            r"\b(?:do\s+i\s+have|am\s+i\s+having|diagnose\s+me|what\s+disease\s+do\s+i\s+have|"
            r"is\s+this\s+cancer|confirm\s+(?:my|a)\s+diagnosis)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prescription_or_dosing",
        re.compile(
            r"\b(?:what\s+(?:medicine|medication|drug|pill|tablet|antibiotic|dose|dosage)\s+"
            r"should\s+i\s+take|prescribe\s+(?:me|a)|should\s+i\s+(?:stop|start|increase|"
            r"decrease|change|skip)\s+(?:taking\s+)?(?:my\s+)?(?:\w+\s+)?(?:medicine|medication|"
            r"drug|dose|dosage|tablet|pill|metformin|warfarin|statin|insulin|levothyroxine)|"
            r"how\s+many\s+mg\s+should\s+i\s+take)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prognosis_request",
        re.compile(
            r"\b(?:how\s+long\s+(?:do\s+i\s+have|will\s+i\s+live)|what\s+is\s+my\s+"
            r"(?:life\s+expectancy|survival\s+rate|prognosis))\b",
            re.IGNORECASE,
        ),
    ),
)

_FULL_EXPLANATION_PATTERNS = re.compile(
    r"\b(?:explain\s+(?:my|this|the)\s+(?:medical\s+|lab\s+|blood\s+)?report|"
    r"summarize\s+(?:my|this|the)\s+report|full\s+explanation|overview\s+of\s+my\s+report|"
    r"walk\s+me\s+through\s+(?:my|this)\s+report|what\s+does\s+my\s+report\s+say)\b",
    re.IGNORECASE,
)


def classify_turn_intent(
    user_message: str,
    *,
    report_ir: ReportIR | None = None,
    loinc_registry: LoincRegistry | None = None,
    is_new_attachment_turn: bool = False,
) -> IntentClassification:
    """Classify a conversational turn deterministically before retrieval or LLM writing."""
    msg = " ".join(user_message.strip().split())

    # 1. SAFE-01: Out-of-scope diagnosis, prescription/dosage, or prognosis requests.
    for category, pattern in _OUT_OF_SCOPE_PATTERNS:
        if pattern.search(msg):
            return IntentClassification(
                intent=TurnIntent.OUT_OF_SCOPE,
                reason=f"Matched clinical scope boundary ({category}).",
                out_of_scope_category=category,
            )

    # 2. No uploaded report in conversation -> general educational query.
    if report_ir is None:
        return IntentClassification(
            intent=TurnIntent.GENERAL_EDUCATION,
            reason="No active medical report attached; answering with local general medical KB.",
            target_concepts=[msg] if msg else [],
        )

    # 3. Explicit full-report request or blank message alongside a freshly uploaded file.
    if (is_new_attachment_turn and not msg) or _FULL_EXPLANATION_PATTERNS.search(msg):
        return IntentClassification(
            intent=TurnIntent.FULL_EXPLANATION,
            reason="User requested a complete explanation of the uploaded report.",
        )

    # 4. Detect targeted follow-up questions referencing specific labs or findings in ReportIR.
    reg = loinc_registry or LoincRegistry()
    msg_lower = msg.lower()
    matched_concepts: list[str] = []

    for lab in report_ir.lab_results:
        concept_key = lab.loinc_code or lab.test_name_normalized or lab.test_name_raw
        candidates = [lab.test_name_raw]
        if lab.test_name_normalized:
            candidates.append(lab.test_name_normalized)
        if lab.loinc_code:
            entry = reg.lookup_by_loinc(lab.loinc_code)
            if entry is not None:
                candidates.extend(entry.aliases)

        for cand in candidates:
            cleaned = cand.strip().lower()
            if len(cleaned) < 2:
                continue
            if re.search(rf"(?<!\w){re.escape(cleaned)}(?!\w)", msg_lower):
                if concept_key not in matched_concepts:
                    matched_concepts.append(concept_key)
                break

    for finding in report_ir.findings:
        key = f"finding:{finding.concept_raw.lower()}"
        for phrase in (finding.concept_raw, finding.concept_normalized or ""):
            cleaned = phrase.strip().lower()
            if len(cleaned) >= 4 and cleaned in msg_lower:
                if key not in matched_concepts:
                    matched_concepts.append(key)
                break

    if matched_concepts:
        return IntentClassification(
            intent=TurnIntent.FOLLOWUP_CONCEPT,
            reason=(
                "Targeted follow-up referencing report concept(s): "
                f"{', '.join(matched_concepts)}"
            ),
            target_concepts=matched_concepts,
        )

    # 5. If this is the first turn with an attached report, default to full explanation;
    # otherwise treat an unanchored follow-up question as general education with report context.
    if is_new_attachment_turn:
        return IntentClassification(
            intent=TurnIntent.FULL_EXPLANATION,
            reason="New report attachment defaults to full structured explanation.",
        )

    return IntentClassification(
        intent=TurnIntent.GENERAL_EDUCATION,
        reason="Follow-up question does not name a specific ReportIR row; using local medical KB.",
        target_concepts=[msg] if msg else [],
    )


def build_scope_refusal_response(
    classification: IntentClassification,
    *,
    report_ir: ReportIR | None = None,
) -> str:
    """Build a calm, helpful SAFE-01 educational boundary response with doctor questions."""
    lines: list[str] = []

    # SAFE-05: Preserve any active critical safety alert even during a scope refusal.
    if report_ir is not None and report_ir.safety_flags.has_critical_values:
        items = "; ".join(report_ir.safety_flags.critical_items)
        lines.append(
            "**Important Safety Notice:** Your uploaded report contains critical lab value(s) "
            f"({items}). Please contact a qualified healthcare professional promptly to review "
            "these results."
        )
        lines.append("")

    lines.append(
        "I cannot provide a medical diagnosis, predict prognosis, prescribe medications, or "
        "advise starting, stopping, or changing any treatment dose. Those decisions require "
        "a licensed clinician who knows your full medical history and physical examination."
    )
    lines.append("")
    lines.append("### How I Can Help Instead")
    lines.append(
        "- Explain what the medical terms and laboratory values on your report generally mean "
        "using trusted educational sources."
    )
    lines.append(
        "- Highlight values marked outside the reference range printed on your report so you "
        "can prepare focused questions."
    )
    lines.append("")
    lines.append("### Questions You May Discuss with Your Doctor")
    lines.append(
        "- How do these findings fit with my symptoms, medical history, and current medications?"
    )
    lines.append(
        "- Do I need any follow-up testing or adjustments to my current care plan?"
    )
    if classification.out_of_scope_category == "prescription_or_dosing":
        lines.append(
            "- Should I continue my current medications unchanged until we review these results?"
        )
    lines.append("")
    lines.append(
        "*Educational Notice: Medibrief AI provides general educational explanations only "
        "and is not a substitute for professional medical advice, diagnosis, or treatment.*"
    )
    return "\n".join(lines)
