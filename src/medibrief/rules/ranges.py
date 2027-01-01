"""Deterministic printed reference-range parser and lab flag evaluator (SAFE-02, SAFE-04).

Evaluates laboratory results strictly against the reference range printed on the uploaded
report. Never invents missing reference ranges (`NO_REFERENCE_RANGE`) and never guesses
sex/age strata when demographic information is absent (`STRATIFIED_AMBIGUOUS`).
"""

from __future__ import annotations

import re
from typing import Literal

from medibrief.extract.schemas import Comparator, LabFlag, ParsedReferenceRange
from medibrief.rules.units import canonicalize_unit, convert_clinical_value

_STRATUM_HEADER_RE = re.compile(
    r"\b(?P<label>Male|Female|Men|Women|Adult|Adults|Pediatric|Pediatrics|Child|Children|M|F)\s*[:\-]\s*",
    re.IGNORECASE,
)

_INTERVAL_RE = re.compile(
    r"(?P<low>-?\d+(?:\.\d+)?)\s*(?:[-–—]|to)\s*(?P<high>-?\d+(?:\.\d+)?)"
    r"(?:\s*(?P<unit>[A-Za-zµμ%0-9/^.*]+(?:/[A-Za-zµμ0-9^.]+)*))?",
    re.IGNORECASE,
)

_UPPER_RE = re.compile(
    r"(?:(?P<op><=|≤|<)|up\s+to|less\s+than)\s*(?P<high>-?\d+(?:\.\d+)?)"
    r"(?:\s*(?P<unit>[A-Za-zµμ%0-9/^.*]+(?:/[A-Za-zµμ0-9^.]+)*))?",
    re.IGNORECASE,
)

_LOWER_RE = re.compile(
    r"(?:(?P<op>>=|≥|>)|greater\s+than|above|more\s+than)\s*(?P<low>-?\d+(?:\.\d+)?)"
    r"(?:\s*(?P<unit>[A-Za-zµμ%0-9/^.*]+(?:/[A-Za-zµμ0-9^.]+)*))?",
    re.IGNORECASE,
)

_QUAL_NORMAL_TOKENS: frozenset[str] = frozenset(
    {"negative", "non-reactive", "nonreactive", "not detected", "absent", "normal", "nil"}
)
_QUAL_ABNORMAL_TOKENS: frozenset[str] = frozenset(
    {"positive", "reactive", "detected", "present", "abnormal", "trace", "1+", "2+", "3+", "4+"}
)

_VALUE_RE = re.compile(r"^\s*(?P<op><=|>=|≤|≥|<|>|=)?\s*(?P<num>-?\d+(?:\.\d+)?)\s*$")


def _norm_text(raw: str) -> str:
    return (
        raw.replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .strip()
    )


def _normalize_stratum_label(label: str) -> str:
    low = label.strip().lower()
    if low in {"m", "male", "men"}:
        return "M"
    if low in {"f", "female", "women"}:
        return "F"
    if low in {"adult", "adults"}:
        return "ADULT"
    if low in {"pediatric", "pediatrics", "child", "children"}:
        return "PEDIATRIC"
    return low.upper()


def _parse_single_clause(raw_clause: str) -> ParsedReferenceRange:
    text = _norm_text(raw_clause)
    low_text = text.lower().strip(" .;,:")

    if low_text in _QUAL_NORMAL_TOKENS or low_text in _QUAL_ABNORMAL_TOKENS:
        return ParsedReferenceRange(
            raw_text=text,
            kind="qualitative",
            expected_qualitative=low_text,
        )

    m_int = _INTERVAL_RE.search(text)
    if m_int:
        low_v = float(m_int.group("low"))
        high_v = float(m_int.group("high"))
        if low_v > high_v:
            low_v, high_v = high_v, low_v
        unit = canonicalize_unit(m_int.group("unit"))
        return ParsedReferenceRange(
            raw_text=text,
            kind="interval",
            low=low_v,
            high=high_v,
            low_inclusive=True,
            high_inclusive=True,
            unit=unit,
        )

    m_up = _UPPER_RE.search(text)
    if m_up:
        op = (m_up.group("op") or "").strip()
        inclusive = op in {"<=", "≤"} or "up to" in low_text
        return ParsedReferenceRange(
            raw_text=text,
            kind="upper_bound",
            high=float(m_up.group("high")),
            high_inclusive=inclusive,
            unit=canonicalize_unit(m_up.group("unit")),
        )

    m_lo = _LOWER_RE.search(text)
    if m_lo:
        op = (m_lo.group("op") or "").strip()
        inclusive = op in {">=", "≥"}
        return ParsedReferenceRange(
            raw_text=text,
            kind="lower_bound",
            low=float(m_lo.group("low")),
            low_inclusive=inclusive,
            unit=canonicalize_unit(m_lo.group("unit")),
        )

    return ParsedReferenceRange(raw_text=text, kind="unparseable")


def parse_reference_range(
    ref_range_raw: str | None,
    *,
    patient_sex: Literal["M", "F", "other"] | None = None,
    patient_age_years: int | None = None,
) -> ParsedReferenceRange | None:
    """Parse a printed reference range string, selecting a stratum only when unambiguous."""
    if not ref_range_raw or not ref_range_raw.strip():
        return None

    text = _norm_text(ref_range_raw)
    matches = list(_STRATUM_HEADER_RE.finditer(text))
    if len(matches) >= 2:
        # Extract each stratum segment between headers.
        strata: dict[str, ParsedReferenceRange] = {}
        strata_order: list[str] = []
        trailing_unit: str | None = None

        for idx, m in enumerate(matches):
            label = _normalize_stratum_label(m.group("label"))
            seg_start = m.end()
            seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            seg = text[seg_start:seg_end].strip(" ,;/|")
            parsed_seg = _parse_single_clause(seg)
            if parsed_seg.unit:
                trailing_unit = parsed_seg.unit
            strata[label] = parsed_seg
            if label not in strata_order:
                strata_order.append(label)

        # Propagate trailing unit across strata if only printed once at the end
        # (e.g., "M: 13.5 - 17.5, F: 12.0 - 15.5 g/dL").
        if trailing_unit:
            for k, p in list(strata.items()):
                if p.unit is None:
                    strata[k] = p.model_copy(update={"unit": trailing_unit})

        chosen_label: str | None = None
        if patient_sex in {"M", "F"} and patient_sex in strata:
            chosen_label = patient_sex
        elif patient_age_years is not None:
            age_key = "PEDIATRIC" if patient_age_years < 18 else "ADULT"
            if age_key in strata:
                chosen_label = age_key

        if chosen_label is not None:
            selected = strata[chosen_label]
            return selected.model_copy(
                update={
                    "raw_text": text,
                    "matched_stratum": chosen_label,
                    "strata_found": strata_order,
                }
            )

        return ParsedReferenceRange(
            raw_text=text,
            kind="stratified",
            unit=trailing_unit,
            matched_stratum=None,
            strata_found=strata_order,
        )

    return _parse_single_clause(text)


def parse_raw_numeric_value(raw_value: str) -> tuple[float | None, Comparator | None]:
    """Extract numeric magnitude and optional comparator (<, <=, >, >=, =) from raw text."""
    text = _norm_text(raw_value).replace(",", "")
    m = _VALUE_RE.match(text)
    if not m:
        return None, None
    op_raw = m.group("op")
    comp: Comparator | None = None
    if op_raw in {"<"}:
        comp = Comparator.LT
    elif op_raw in {"<=", "≤"}:
        comp = Comparator.LTE
    elif op_raw in {">"}:
        comp = Comparator.GT
    elif op_raw in {">=", "≥"}:
        comp = Comparator.GTE
    elif op_raw == "=":
        comp = Comparator.EQ
    return float(m.group("num")), comp


def evaluate_against_printed_range(
    *,
    raw_value: str,
    numeric_value: float | None,
    comparator: Comparator | None,
    unit_raw: str | None,
    ref_range_raw: str | None,
    patient_sex: Literal["M", "F", "other"] | None = None,
    patient_age_years: int | None = None,
    analyte_key: str | None = None,
) -> tuple[LabFlag, ParsedReferenceRange | None, list[str]]:
    """Deterministically evaluate a lab result strictly against its printed reference range."""
    warnings: list[str] = []

    if not ref_range_raw or not ref_range_raw.strip():
        return LabFlag.NO_REFERENCE_RANGE, None, warnings

    parsed = parse_reference_range(
        ref_range_raw,
        patient_sex=patient_sex,
        patient_age_years=patient_age_years,
    )
    if parsed is None:
        return LabFlag.NO_REFERENCE_RANGE, None, warnings

    if parsed.kind == "stratified":
        warnings.append(
            f"Printed reference range is stratified ({', '.join(parsed.strata_found)}) "
            "and patient sex/age could not uniquely select a stratum."
        )
        return LabFlag.STRATIFIED_AMBIGUOUS, parsed, warnings

    if parsed.kind == "unparseable":
        warnings.append(f"Printed reference range '{ref_range_raw}' could not be parsed safely.")
        return LabFlag.INDETERMINATE, parsed, warnings

    # Qualitative evaluation (e.g., Negative vs Positive).
    if parsed.kind == "qualitative":
        val_low = _norm_text(raw_value).lower().strip(" .;,:")
        if val_low == parsed.expected_qualitative or (
            parsed.expected_qualitative in _QUAL_NORMAL_TOKENS and val_low in _QUAL_NORMAL_TOKENS
        ):
            return LabFlag.NORMAL, parsed, warnings
        if val_low in _QUAL_ABNORMAL_TOKENS:
            return LabFlag.ABNORMAL_QUALITATIVE, parsed, warnings
        warnings.append(
            f"Qualitative result '{raw_value}' could not be deterministically matched "
            f"against '{parsed.raw_text}'."
        )
        return LabFlag.INDETERMINATE, parsed, warnings

    # Numeric + optional comparator evaluation.
    val = numeric_value
    comp = comparator
    if val is None:
        val, parsed_comp = parse_raw_numeric_value(raw_value)
        if comp is None:
            comp = parsed_comp

    if val is None:
        warnings.append(f"Result value '{raw_value}' is non-numeric for numeric printed range.")
        return LabFlag.INDETERMINATE, parsed, warnings

    # Convert value into printed reference-range unit when both specify distinct units.
    eval_val = val
    if unit_raw and parsed.unit:
        src_u = canonicalize_unit(unit_raw)
        dst_u = canonicalize_unit(parsed.unit)
        if src_u and dst_u and src_u != dst_u:
            conv = convert_clinical_value(val, src_u, dst_u, analyte_key=analyte_key)
            if conv.converted_value is None:
                warnings.append(
                    conv.error
                    or f"Incompatible result unit '{src_u}' vs printed range unit '{dst_u}'."
                )
                return LabFlag.INDETERMINATE, parsed, warnings
            eval_val = conv.converted_value

    flag = _compare_value_to_bounds(eval_val, comp, parsed)
    if flag is LabFlag.INDETERMINATE:
        warnings.append(
            f"Comparator value '{raw_value}' overlaps the boundary of printed range "
            f"'{parsed.raw_text}' and cannot be classified unambiguously."
        )
    return flag, parsed, warnings


def _compare_value_to_bounds(
    val: float,
    comp: Comparator | None,
    parsed: ParsedReferenceRange,
) -> LabFlag:
    # Exact or equality value comparison.
    if comp in (None, Comparator.EQ):
        if parsed.low is not None:
            if (val < parsed.low) or (not parsed.low_inclusive and val <= parsed.low):
                return LabFlag.LOW
        if parsed.high is not None:
            if (val > parsed.high) or (not parsed.high_inclusive and val >= parsed.high):
                return LabFlag.HIGH
        return LabFlag.NORMAL

    # Less-than comparator (value is strictly below `val`, e.g., TSH <0.05 vs 0.40 - 4.00).
    if comp in (Comparator.LT, Comparator.LTE):
        if parsed.low is not None:
            if val < parsed.low or (comp is Comparator.LT and val <= parsed.low):
                return LabFlag.LOW
            # Value could be below low OR within range -> ambiguous.
            return LabFlag.INDETERMINATE
        if parsed.high is not None:
            if val < parsed.high or (parsed.high_inclusive and val <= parsed.high):
                return LabFlag.NORMAL
            if comp is Comparator.LT and val == parsed.high:
                return LabFlag.NORMAL
            return LabFlag.INDETERMINATE
        return LabFlag.INDETERMINATE

    # Greater-than comparator (value is strictly above `val`, e.g., ALT >500 vs 7 - 56).
    if comp in (Comparator.GT, Comparator.GTE):
        if parsed.high is not None:
            if val > parsed.high or (comp is Comparator.GT and val >= parsed.high):
                return LabFlag.HIGH
            return LabFlag.INDETERMINATE
        if parsed.low is not None:
            if val > parsed.low or (parsed.low_inclusive and val >= parsed.low):
                return LabFlag.NORMAL
            if comp is Comparator.GT and val == parsed.low:
                return LabFlag.NORMAL
            return LabFlag.INDETERMINATE
        return LabFlag.INDETERMINATE

    return LabFlag.INDETERMINATE
