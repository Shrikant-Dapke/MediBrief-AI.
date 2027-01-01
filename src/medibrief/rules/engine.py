"""Unified local deterministic clinical rules engine & OCR integrity cross-check (P1, SAFE-07)."""

from __future__ import annotations

from typing import Literal

from medibrief.extract.schemas import (
    CertaintyStatus,
    LabFlag,
    LabResult,
    ReportIR,
    SafetyFlags,
)
from medibrief.rules.critical import CriticalValueChecker
from medibrief.rules.ranges import evaluate_against_printed_range, parse_raw_numeric_value
from medibrief.rules.units import canonicalize_unit
from medibrief.terms.loinc import LoincRegistry

_HIGH_PRINTED_FLAGS: frozenset[str] = frozenset(
    {"h", "hh", "high", "crit high", "critical high", "critical_high", "↑", "↑↑", "hi", "a+"}
)
_LOW_PRINTED_FLAGS: frozenset[str] = frozenset(
    {"l", "ll", "low", "crit low", "critical low", "critical_low", "↓", "↓↓", "lo"}
)
_NORMAL_PRINTED_FLAGS: frozenset[str] = frozenset({"n", "normal", "wnl", "within range"})
_ABNORMAL_GENERIC_FLAGS: frozenset[str] = frozenset({"a", "abn", "abnormal", "*"})


def _normalize_printed_flag(
    flag: str | None,
) -> Literal["high", "low", "normal", "abnormal"] | None:
    if not flag or not flag.strip():
        return None
    low = " ".join(flag.strip().lower().split())
    if low in _HIGH_PRINTED_FLAGS:
        return "high"
    if low in _LOW_PRINTED_FLAGS:
        return "low"
    if low in _NORMAL_PRINTED_FLAGS:
        return "normal"
    if low in _ABNORMAL_GENERIC_FLAGS:
        return "abnormal"
    return None


def check_ocr_flag_mismatch(
    printed_flag: str | None,
    computed_flag: LabFlag,
) -> tuple[bool, str | None]:
    """Detect contradictions between the report's printed flag and deterministic range math."""
    p_dir = _normalize_printed_flag(printed_flag)
    if p_dir is None:
        return False, None

    # Do not invent a mismatch when the printed range itself was missing or ambiguous.
    if computed_flag in {
        LabFlag.NO_REFERENCE_RANGE,
        LabFlag.STRATIFIED_AMBIGUOUS,
        LabFlag.INDETERMINATE,
    }:
        return False, None

    computed_high = computed_flag in {LabFlag.HIGH, LabFlag.CRITICAL_HIGH}
    computed_low = computed_flag in {LabFlag.LOW, LabFlag.CRITICAL_LOW}
    computed_normal = computed_flag is LabFlag.NORMAL
    computed_abnormal = not computed_normal

    mismatch = False
    if p_dir == "high" and not computed_high:
        mismatch = True
    elif p_dir == "low" and not computed_low:
        mismatch = True
    elif p_dir == "normal" and not computed_normal:
        mismatch = True
    elif p_dir == "abnormal" and not computed_abnormal:
        mismatch = True

    if not mismatch:
        return False, None

    return (
        True,
        f"Printed flag '{printed_flag}' disagrees with deterministic calculation "
        f"'{computed_flag.value}' against the printed reference range. Please verify "
        "this value visually on the original report (possible OCR or printing discrepancy).",
    )


class DeterministicClinicalRulesEngine:
    """Applies local LOINC normalization, printed-range math, critical values, and OCR checks."""

    def __init__(
        self,
        *,
        loinc_registry: LoincRegistry | None = None,
        critical_checker: CriticalValueChecker | None = None,
    ) -> None:
        self._loinc = loinc_registry or LoincRegistry()
        self._critical = critical_checker or CriticalValueChecker()

    def evaluate_lab(
        self,
        lab: LabResult,
        *,
        patient_sex: Literal["M", "F", "other"] | None = None,
        patient_age_years: int | None = None,
    ) -> LabResult:
        """Deterministically normalize and evaluate a single LabResult."""
        enriched = self._loinc.normalize_lab_result(lab)
        match = self._loinc.resolve(enriched.test_name_raw)
        analyte_key = match.analyte_key if match else None

        # Parse numeric value + comparator cleanly if extractor omitted numeric_value.
        num_val = enriched.numeric_value
        comp = enriched.comparator
        if num_val is None and enriched.raw_value:
            parsed_num, parsed_comp = parse_raw_numeric_value(enriched.raw_value)
            num_val = parsed_num
            if comp is None:
                comp = parsed_comp

        unit_canon = canonicalize_unit(enriched.unit_raw)

        flag, parsed_range, range_warnings = evaluate_against_printed_range(
            raw_value=enriched.raw_value,
            numeric_value=num_val,
            comparator=comp,
            unit_raw=enriched.unit_raw,
            ref_range_raw=enriched.ref_range_raw,
            patient_sex=patient_sex,
            patient_age_years=patient_age_years,
            analyte_key=analyte_key,
        )

        crit = self._critical.evaluate(
            numeric_value=num_val,
            comparator=comp,
            unit_raw=enriched.unit_raw,
            loinc_code=enriched.loinc_code,
            analyte_key=analyte_key,
        )
        final_flag = crit.flag if (crit.is_critical and crit.flag is not None) else flag

        ocr_mismatch, mismatch_detail = check_ocr_flag_mismatch(enriched.printed_flag, final_flag)
        merged_warnings = list(dict.fromkeys([*enriched.warnings, *range_warnings]))
        if mismatch_detail:
            merged_warnings.append(mismatch_detail)

        return enriched.model_copy(
            update={
                "numeric_value": num_val,
                "comparator": comp,
                "unit_canonical": unit_canon,
                "parsed_range": parsed_range,
                "computed_flag": final_flag,
                "is_critical": crit.is_critical,
                "critical_rule_matched": crit.rule_id,
                "ocr_mismatch_warning": ocr_mismatch,
                "ocr_mismatch_detail": mismatch_detail,
                "warnings": merged_warnings,
            }
        )

    def evaluate_report(self, report: ReportIR) -> ReportIR:
        """Apply deterministic local clinical rules across all labs and compute SafetyFlags."""
        evaluated_labs = [
            self.evaluate_lab(
                lab,
                patient_sex=report.patient_sex,
                patient_age_years=report.patient_age_years,
            )
            for lab in report.lab_results
        ]

        critical_items = [
            lab.test_name_normalized or lab.test_name_raw
            for lab in evaluated_labs
            if lab.is_critical
        ]
        ocr_mismatch_items = [
            lab.test_name_normalized or lab.test_name_raw
            for lab in evaluated_labs
            if lab.ocr_mismatch_warning
        ]
        missing_range_items = [
            lab.test_name_normalized or lab.test_name_raw
            for lab in evaluated_labs
            if lab.computed_flag is LabFlag.NO_REFERENCE_RANGE
        ]
        has_stratified = any(
            lab.computed_flag is LabFlag.STRATIFIED_AMBIGUOUS for lab in evaluated_labs
        )
        has_hedged = any(
            f.status in {CertaintyStatus.POSSIBLE, CertaintyStatus.CONDITIONAL}
            for f in report.findings
        )

        safety = SafetyFlags(
            has_critical_values=bool(critical_items),
            critical_items=critical_items,
            has_ocr_mismatch=bool(ocr_mismatch_items),
            ocr_mismatch_items=ocr_mismatch_items,
            has_missing_reference_ranges=bool(missing_range_items),
            missing_range_items=missing_range_items,
            has_stratified_ambiguous=has_stratified,
            has_hedged_findings=has_hedged,
        )

        return report.model_copy(
            update={
                "lab_results": evaluated_labs,
                "safety_flags": safety,
            }
        )
