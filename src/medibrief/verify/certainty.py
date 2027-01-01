"""Stage 4: Local certainty & hedging preservation verifier (`certainty.py`, SAFE-03).

Uses local `medspaCy` ConText (`ClinicalContextAnalyzer`) plus deterministic certainty rules
to ensure hedged (`possible`, `conditional`) or negated (`absent`) ReportIR findings are
NEVER escalated into definitive diagnostic claims.
"""

from __future__ import annotations

import re

from medibrief.extract.schemas import CertaintyStatus, ReportIR
from medibrief.terms.context_nlp import ClinicalContextAnalyzer
from medibrief.verify.numbers import normalize_unicode_numbers
from medibrief.verify.schemas import CheckStatus, StageResult

_HEDGE_WORDS_RE = re.compile(
    r"\b(?:cannot\s+exclude|can\s+not\s+exclude|cannot\s+rule\s+out|possible|possibly|"
    r"probable|probably|may\s+(?:represent|suggest|indicate|be|reflect)|might\s+be|"
    r"could\s+(?:be|represent|indicate)|uncertain|not\s+(?:a\s+)?confirmed|"
    r"not\s+definitive|suspected|suggestive\s+of|questionable|potential|unconfirmed)\b",
    re.IGNORECASE,
)
_DEFINITIVE_ESCALATION_RE = re.compile(
    r"\b(?:you\s+have\s+|confirms?\s+(?:that\s+you\s+have\s+)?|definitely\s+(?:have|shows?)|"
    r"definitive\s+diagnosis\s+of|diagnosed\s+with|proves?\s+you\s+have)\b",
    re.IGNORECASE,
)
_NEGATION_WORDS_RE = re.compile(
    r"\b(?:no\s+evidence|no\s+|not\s+seen|absent|negative|ruled\s+out|without\s+|denied)\b",
    re.IGNORECASE,
)


_BOLD_SUBHEADING_RE = re.compile(r"^\*\*[^*]+\*\*:?$")
_PATIENT_ATTRIBUTION_RE = re.compile(
    r"\b(?:you\s+have|your\s+(?:report|scan|test|result)|diagnosed\s+with|confirms?\s+you)\b",
    re.IGNORECASE,
)


def _split_patient_sentences(text: str) -> list[str]:
    """Return patient-attributed sentences (excluding general education glossary definitions)."""
    norm = normalize_unicode_numbers(text)
    sentences: list[str] = []
    in_general_edu = False
    in_questions = False

    for raw_line in norm.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            low = line.lower()
            in_general_edu = "general medical context" in low or "educational" in low
            in_questions = "question" in low
            continue
        if in_questions:
            continue
        # Skip standalone bold subheadings (e.g. "**Early Hepatic Steatosis (Fatty Liver)**").
        if _BOLD_SUBHEADING_RE.match(line):
            continue

        cleaned = line.lstrip("> -*•").strip()
        if not cleaned or _BOLD_SUBHEADING_RE.match(cleaned) or cleaned.endswith(":"):
            continue
        for part in re.split(r"(?<=[.!?])\s+", cleaned):
            p = part.strip()
            if not p or p.endswith("?"):
                continue
            if in_general_edu and not _PATIENT_ATTRIBUTION_RE.search(p):
                continue
            sentences.append(p)
    return sentences


def verify_certainty_preservation(
    draft_text: str,
    *,
    report_ir: ReportIR | None,
    context_analyzer: ClinicalContextAnalyzer | None = None,
) -> StageResult:
    """Verify hedged and negated ReportIR findings keep their exact certainty status."""
    if report_ir is None or not report_ir.findings:
        return StageResult(
            stage_name="certainty",
            status=CheckStatus.PASS,
            details={"checked_findings": 0},
        )

    analyzer = context_analyzer or ClinicalContextAnalyzer()
    sentences = _split_patient_sentences(draft_text)
    failures: list[str] = []
    checked = 0

    for finding in report_ir.findings:
        if finding.status not in {
            CertaintyStatus.POSSIBLE,
            CertaintyStatus.CONDITIONAL,
            CertaintyStatus.ABSENT,
        }:
            continue

        checked += 1
        terms = [finding.concept_raw.lower()]
        if finding.concept_normalized:
            terms.append(finding.concept_normalized.lower())

        matching_sents = [s for s in sentences if any(t in s.lower() for t in terms if len(t) >= 4)]
        if not matching_sents:
            continue

        for sent in matching_sents:
            # Ignore doctor questions ("Could this represent...?").
            if sent.rstrip().endswith("?"):
                continue

            # Ignore pure general-education definitions tagged with [SRC:...].
            if (
                "[SRC:" in sent
                and "your report" not in sent.lower()
                and "you have" not in sent.lower()
            ):
                continue

            assertion = analyzer.analyze_concepts(sent, [finding.concept_raw]).get(
                finding.concept_raw
            )
            assertion_status = (
                assertion.status if assertion is not None else CertaintyStatus.PRESENT
            )
            if finding.status in {CertaintyStatus.POSSIBLE, CertaintyStatus.CONDITIONAL}:
                has_explicit_hedge = bool(_HEDGE_WORDS_RE.search(sent)) or assertion_status in {
                    CertaintyStatus.POSSIBLE,
                    CertaintyStatus.CONDITIONAL,
                }
                has_definitive_claim = bool(_DEFINITIVE_ESCALATION_RE.search(sent))
                if has_definitive_claim or not has_explicit_hedge:
                    failures.append(
                        f"Certainty escalation (SAFE-03) for hedged finding "
                        f"'{finding.concept_raw}' "
                        f"(original hedge: '{finding.hedge_phrase or finding.status.value}'): "
                        f"sentence '{sent[:140]}' removes or overstates uncertainty."
                    )
                    break

            elif finding.status == CertaintyStatus.ABSENT:
                has_negation = (
                    assertion_status == CertaintyStatus.ABSENT
                    or bool(_NEGATION_WORDS_RE.search(sent))
                )
                if not has_negation:
                    failures.append(
                        f"Negation dropped (SAFE-03) for absent finding '{finding.concept_raw}': "
                        f"sentence '{sent[:140]}' presents an absent finding as present."
                    )
                    break

    status = CheckStatus.HARD_FAIL if failures else CheckStatus.PASS
    return StageResult(
        stage_name="certainty",
        status=status,
        failures=failures,
        details={"checked_findings": checked},
    )
