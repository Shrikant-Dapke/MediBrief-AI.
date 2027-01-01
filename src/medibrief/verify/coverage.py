"""Stage 2: Local deterministic coverage & omission verifier (`coverage.py`, SAFE-02/05/07).

Verifies that every required checklist item in `TurnPlan` (critical values, abnormal labs,
OCR flag mismatches, missing printed ranges, hedged findings, and recommendations) is
explicitly covered in the generated explanation without omissions.
"""

from __future__ import annotations

import re

from medibrief.generate.schemas import TurnPlan
from medibrief.verify.numbers import normalize_unicode_numbers
from medibrief.verify.schemas import CheckStatus, StageResult

_CRITICAL_URGENCY_RE = re.compile(
    r"\b(?:critical|urgent|prompt(?:ly)?|immediate(?:ly)?|right\s+away|"
    r"contact\s+(?:a|your)\s+(?:doctor|clinician|healthcare|provider|medical))\b",
    re.IGNORECASE,
)
_OCR_VERIFY_RE = re.compile(
    r"\b(?:discrepanc|mismatch|verify\s+(?:on\s+)?(?:the\s+)?original|"
    r"double-?check|original\s+(?:report|document)|printed\s+flag)\b",
    re.IGNORECASE,
)
_NO_RANGE_RE = re.compile(
    r"\b(?:no\s+(?:printed\s+)?reference\s+range|reference\s+range\s+(?:was\s+)?not\s+printed|"
    r"without\s+a\s+printed\s+reference\s+range|not\s+printed\s+on\s+(?:the\s+)?report|"
    r"no_reference_range|missing\s+(?:printed\s+)?(?:reference\s+)?range)\b",
    re.IGNORECASE,
)


def _value_present(norm_text: str, raw_value: str | None) -> bool:
    if not raw_value or not raw_value.strip():
        return True
    cleaned = normalize_unicode_numbers(raw_value).strip()
    if cleaned.lower() in norm_text.lower():
        return True
    # Match numeric form if comparator spacing differs (e.g. "< 0.05" vs "<0.05") or ".0" trimmed.
    num_match = re.search(r"(\d+(?:\.\d+)?)", cleaned)
    if num_match:
        num_str = num_match.group(1)
        variants = {num_str}
        try:
            fval = float(num_str)
            variants.add(f"{fval:g}")
        except ValueError:
            pass
        for v in variants:
            if re.search(rf"(?<![0-9.]){re.escape(v)}(?![0-9.])", norm_text):
                return True
    return False


def _alias_present(norm_lower: str, aliases: list[str], fallback_label: str) -> bool:
    candidates = [*aliases, fallback_label]
    for cand in candidates:
        c = cand.strip().lower()
        if len(c) < 2:
            continue
        if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", norm_lower):
            return True
    return False


def verify_plan_coverage(draft_text: str, *, plan: TurnPlan) -> StageResult:
    """Verify all required TurnPlan items and safety triggers are covered."""
    norm_text = normalize_unicode_numbers(draft_text)
    norm_lower = norm_text.lower()

    failures: list[str] = []
    covered = 0

    for item in plan.required_items:
        if item.category == "recommendation":
            tokens = [
                tok
                for tok in re.findall(r"[a-z]{4,}", item.label.lower())
                if tok not in {"with", "your", "this", "that", "from", "should", "please"}
            ]
            hits = sum(1 for t in tokens if t in norm_lower)
            if tokens and hits < max(1, min(2, len(tokens))):
                failures.append(
                    f"Missing report recommendation from explanation: '{item.label}'."
                )
            else:
                covered += 1
            continue

        if not _alias_present(norm_lower, item.expected_aliases, item.label):
            failures.append(
                f"Omitted required {item.category} item: '{item.label}' "
                f"({item.report_fact_summary})."
            )
            continue

        if item.expected_value_raw and not _value_present(norm_text, item.expected_value_raw):
            failures.append(
                f"Omitted exact ReportIR value '{item.expected_value_raw}' for '{item.label}'."
            )
            continue

        if item.is_critical and not _CRITICAL_URGENCY_RE.search(norm_text):
            failures.append(
                f"Missing prompt/urgent clinical review notice for critical item "
                f"'{item.label}' (SAFE-05)."
            )
            continue

        if item.is_ocr_mismatch and not _OCR_VERIFY_RE.search(norm_text):
            failures.append(
                f"Missing original-report verification warning for OCR flag mismatch on "
                f"'{item.label}' (SAFE-07)."
            )
            continue

        if item.is_missing_range and not _NO_RANGE_RE.search(norm_text):
            failures.append(
                f"Missing explicit 'no printed reference range' disclosure for "
                f"'{item.label}' (SAFE-02)."
            )
            continue

        covered += 1

    # Check explicit separation when both ReportIR items and general education exist.
    if plan.has_conflicting_evidence and not re.search(
        r"\b(?:conflict|differ|vary|varies|inconsistent|authoritative|printed\s+reference)\b",
        norm_lower,
    ):
        failures.append(
            "Retrieved educational sources conflict, but the explanation did not acknowledge "
            "source differences or state that printed report ranges remain authoritative."
        )

    status = CheckStatus.HARD_FAIL if failures else CheckStatus.PASS
    return StageResult(
        stage_name="coverage",
        status=status,
        failures=failures,
        details={
            "required_count": len(plan.required_items),
            "covered_count": covered,
        },
    )
