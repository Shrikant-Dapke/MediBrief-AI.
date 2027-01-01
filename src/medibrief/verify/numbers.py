"""Stage 1: Local deterministic numeric consistency verifier (`numbers.py`, SAFE-02 & SAFE-04).

Normalizes Unicode spaces and dashes emitted by LLMs (e.g., `\u202f`, `\u2013` per TRD §4.1)
and checks every patient-specific numerical value and printed reference range against the
authoritative `ReportIR`. Hard-fails on any fabricated/mismatched number or invented range
without silently rewriting clinical facts.
"""

from __future__ import annotations

import re

from medibrief.extract.schemas import LabFlag, LabResult, ReportIR
from medibrief.generate.schemas import TurnPlan
from medibrief.verify.schemas import CheckStatus, StageResult

_CITATION_TAG_RE = re.compile(r"\[(?:Report\s+p\.\d+|SRC:[^\]]+)\]", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+")
_LOINC_CODE_RE = re.compile(r"\b\d{3,6}-\d\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_INVENTED_RANGE_RE = re.compile(
    r"\b(?:reference|normal)\s+range\s*(?:is|of|:)?\s*(?:[<>]=?\s*)?"
    r"\d+(?:\.\d+)?(?:\s*(?:-|to)\s*\d+(?:\.\d+)?)?",
    re.IGNORECASE,
)
_GENERAL_EDU_HEADING_RE = re.compile(
    r"^#{1,4}\s+general\s+medical\s+context",
    re.IGNORECASE,
)
_QUESTIONS_HEADING_RE = re.compile(
    r"^#{1,4}\s+questions\s+to\s+discuss",
    re.IGNORECASE,
)


def normalize_unicode_numbers(text: str) -> str:
    """Normalize Unicode narrow spaces, non-breaking spaces, and dashes (TRD §4.1)."""
    return (
        text.replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2009", " ")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )


def _extract_floats(text: str) -> list[float]:
    cleaned = _URL_RE.sub(" ", text)
    cleaned = _CITATION_TAG_RE.sub(" ", cleaned)
    cleaned = _LOINC_CODE_RE.sub(" ", cleaned)
    cleaned = _ISO_DATE_RE.sub(" ", cleaned)
    # Strip internal policy codes, page references, and analyte digit suffixes (B12, T3, T4, A1c).
    cleaned = re.sub(r"\b(?:SAFE-\d+|(?:page|p\.?)\s*\d+)\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\b(?:B12|T3|T4|A1c|25-OH|CO2|HCO3|HbA1c)\b", " ", cleaned, flags=re.I)
    return [float(m.group(1)) for m in _NUMBER_RE.finditer(cleaned)]


def _allowed_numbers_for_lab(lab: LabResult, report_ir: ReportIR) -> set[float]:
    allowed: set[float] = set()
    if lab.numeric_value is not None:
        allowed.add(round(lab.numeric_value, 4))
    for num in _extract_floats(lab.raw_value):
        allowed.add(round(num, 4))
    if lab.ref_range_raw:
        for num in _extract_floats(lab.ref_range_raw):
            allowed.add(round(num, 4))
    if lab.parsed_range is not None:
        if lab.parsed_range.low is not None:
            allowed.add(round(lab.parsed_range.low, 4))
        if lab.parsed_range.high is not None:
            allowed.add(round(lab.parsed_range.high, 4))
    if report_ir.patient_age_years is not None:
        allowed.add(float(report_ir.patient_age_years))
    return allowed


def _lab_aliases(lab: LabResult) -> list[str]:
    names = [lab.test_name_raw]
    if lab.test_name_normalized:
        names.append(lab.test_name_normalized)
        # Also include parenthetical short form e.g. "ALT" from "Alanine Aminotransferase (ALT)"
        for m in re.findall(r"\(([^)]+)\)", lab.test_name_normalized):
            if len(m.strip()) >= 2:
                names.append(m.strip())
    return list(dict.fromkeys(n.strip() for n in names if len(n.strip()) >= 2))


def _split_patient_lines(text: str) -> list[str]:
    """Extract lines belonging to patient-specific sections (exclude pure general education)."""
    lines: list[str] = []
    in_general_edu = False
    for raw_line in normalize_unicode_numbers(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _GENERAL_EDU_HEADING_RE.match(line):
            in_general_edu = True
            continue
        if _QUESTIONS_HEADING_RE.match(line) or re.match(
            r"^#{1,4}\s+what\s+your\s+report", line, re.I
        ):
            in_general_edu = False
            continue
        if not in_general_edu:
            lines.append(line)
    return lines


def verify_numeric_consistency(
    draft_text: str,
    *,
    report_ir: ReportIR | None,
    plan: TurnPlan | None = None,
) -> StageResult:
    """Verify every patient-attributed number and reference range against ReportIR."""
    if report_ir is None or not report_ir.lab_results:
        return StageResult(
            stage_name="numbers",
            status=CheckStatus.PASS,
            details={"checked_labs": 0},
        )

    failures: list[str] = []
    patient_lines = _split_patient_lines(draft_text)

    # Also build global allowed set across ALL ReportIR labs (for multi-lab comparison sentences).
    all_report_nums: set[float] = set()
    lab_meta: list[tuple[LabResult, list[str], set[float]]] = []
    for lab in report_ir.lab_results:
        allowed = _allowed_numbers_for_lab(lab, report_ir)
        all_report_nums.update(allowed)
        lab_meta.append((lab, _lab_aliases(lab), allowed))

    # Allow numbers explicitly present in retrieved educational bundles only if cited on that line.
    edu_nums: set[float] = set()
    if plan is not None:
        for bundle in plan.educational_bundles.values():
            for p in bundle.passages:
                edu_nums.update(round(n, 4) for n in _extract_floats(p.passage_text))

    checked_mentions = 0
    for line in patient_lines:
        # Skip Markdown table separator lines and pure headings.
        if line.startswith("#") or set(line.replace("|", "").replace("-", "").strip()) == set():
            continue

        matched_labs: list[tuple[LabResult, set[float]]] = []
        line_lower = line.lower()
        for lab, aliases, allowed in lab_meta:
            if any(
                re.search(rf"(?<!\w){re.escape(a.lower())}(?!\w)", line_lower)
                for a in aliases
            ):
                matched_labs.append((lab, allowed))

        if not matched_labs:
            continue

        checked_mentions += 1
        found_nums = _extract_floats(line)
        line_allowed: set[float] = set()
        for _lab, allowed in matched_labs:
            line_allowed.update(allowed)
        # Allow small list ordinals ("1.", "2.") at start of numbered bullets.
        stripped_bullet = re.sub(r"^\d+\.\s+", "", line)
        found_nums = _extract_floats(stripped_bullet)

        has_src_citation = "[SRC:" in line
        for num in found_nums:
            rnum = round(num, 4)
            if rnum in line_allowed or rnum in all_report_nums:
                continue
            if has_src_citation and rnum in edu_nums:
                continue
            lab_names = ", ".join(
                (lab.test_name_normalized or lab.test_name_raw) for lab, _ in matched_labs
            )
            expected_vals = ", ".join(
                f"{lab.test_name_raw}={lab.raw_value} {lab.unit_raw or ''}".strip()
                + (f" (range {lab.ref_range_raw})" if lab.ref_range_raw else " (no printed range)")
                for lab, _ in matched_labs
            )
            failures.append(
                f"Numeric mismatch for {lab_names}: draft states '{num:g}' which does not match "
                f"authoritative ReportIR ({expected_vals})."
            )

        # SAFE-02: Never invent a reference range for a NO_REFERENCE_RANGE lab!
        for lab, _ in matched_labs:
            if lab.computed_flag == LabFlag.NO_REFERENCE_RANGE and not lab.ref_range_raw:
                if _INVENTED_RANGE_RE.search(line) and "no reference range" not in line_lower:
                    failures.append(
                        f"Fabricated reference range for '{lab.test_name_raw}': ReportIR marks "
                        "NO_REFERENCE_RANGE (no range printed on report); do not invent one."
                    )

    status = CheckStatus.HARD_FAIL if failures else CheckStatus.PASS
    return StageResult(
        stage_name="numbers",
        status=status,
        failures=list(dict.fromkeys(failures)),
        details={
            "checked_mentions": checked_mentions,
            "report_lab_count": len(report_ir.lab_results),
        },
    )
