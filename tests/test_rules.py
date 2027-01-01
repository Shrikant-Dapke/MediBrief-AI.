"""Comprehensive unit tests for deterministic clinical rules: pint units, ranges, criticals, OCR."""

from __future__ import annotations

import pytest

from medibrief.extract.schemas import (
    CertaintyStatus,
    ClinicalFinding,
    Comparator,
    LabFlag,
    LabResult,
    ReportIR,
)
from medibrief.privacy.data_class import DataClass
from medibrief.rules.critical import CriticalValueChecker
from medibrief.rules.engine import DeterministicClinicalRulesEngine, check_ocr_flag_mismatch
from medibrief.rules.ranges import evaluate_against_printed_range, parse_reference_range
from medibrief.rules.units import canonicalize_unit, convert_clinical_value


def test_unit_canonicalization_and_pint_dimensional_conversions() -> None:
    assert canonicalize_unit("gm/dL") == "g/dL"
    assert canonicalize_unit("IU/L") == "U/L"
    assert canonicalize_unit("µIU/mL") == "mIU/L"
    assert canonicalize_unit("10^3/µL") == "K/uL"
    assert canonicalize_unit("x10^9/L") == "K/uL"

    # Hemoglobin g/L -> g/dL via pint dimensional conversion.
    res_hb = convert_clinical_value(111.0, "g/L", "g/dL", analyte_key="hemoglobin")
    assert res_hb.converted_value == pytest.approx(11.1, rel=1e-3)

    # Monovalent electrolyte mEq/L <-> mmol/L (1:1).
    res_k = convert_clinical_value(6.4, "mEq/L", "mmol/L", analyte_key="potassium")
    assert res_k.converted_value == pytest.approx(6.4, rel=1e-4)

    # Cell count cells/uL -> K/uL.
    res_plt = convert_clinical_value(45000.0, "cells/uL", "K/uL", analyte_key="platelets")
    assert res_plt.converted_value == pytest.approx(45.0, rel=1e-4)


def test_analyte_molar_mass_conversions_and_incompatible_unit_rejection() -> None:
    # Glucose: 10.0 mmol/L -> 180.18 mg/dL
    glu = convert_clinical_value(10.0, "mmol/L", "mg/dL", analyte_key="glucose")
    assert glu.converted_value == pytest.approx(180.18, rel=1e-3)

    # Creatinine: 176.84 umol/L -> 2.0 mg/dL
    cr = convert_clinical_value(176.84, "µmol/L", "mg/dL", analyte_key="creatinine")
    assert cr.converted_value == pytest.approx(2.0, rel=1e-2)

    # Bilirubin: 34.2 umol/L -> 2.0 mg/dL
    bili = convert_clinical_value(34.2, "umol/L", "mg/dL", analyte_key="bilirubin_total")
    assert bili.converted_value == pytest.approx(2.0, rel=1e-2)

    # Vitamin B12: 200 pmol/L -> ~271 pg/mL
    b12 = convert_clinical_value(200.0, "pmol/L", "pg/mL", analyte_key="vitamin_b12")
    assert b12.converted_value == pytest.approx(271.0, rel=1e-2)

    # Incompatible units MUST return None + explicit error (never guess).
    bad = convert_clinical_value(50.0, "mg/dL", "U/L", analyte_key="alt")
    assert bad.converted_value is None
    assert bad.error is not None


def test_missing_reference_range_never_invents_a_range() -> None:
    flag, parsed, warnings = evaluate_against_printed_range(
        raw_value="310",
        numeric_value=310.0,
        comparator=None,
        unit_raw="pg/mL",
        ref_range_raw=None,
    )
    assert flag is LabFlag.NO_REFERENCE_RANGE
    assert parsed is None
    assert warnings == []

    flag_blank, parsed_blank, _ = evaluate_against_printed_range(
        raw_value="310",
        numeric_value=310.0,
        comparator=None,
        unit_raw="pg/mL",
        ref_range_raw="   ",
    )
    assert flag_blank is LabFlag.NO_REFERENCE_RANGE
    assert parsed_blank is None


def test_interval_one_sided_comparator_qualitative_and_cross_unit_ranges() -> None:
    # Interval: ALT 84 vs 7 - 56 -> HIGH
    f_alt, p_alt, _ = evaluate_against_printed_range(
        raw_value="84",
        numeric_value=84.0,
        comparator=None,
        unit_raw="U/L",
        ref_range_raw="7 - 56 U/L",
    )
    assert f_alt is LabFlag.HIGH
    assert p_alt is not None and p_alt.low == 7.0 and p_alt.high == 56.0

    # One-sided upper bound: HbA1c 5.6 vs < 5.7 -> NORMAL; 5.7 vs < 5.7 -> HIGH
    f_a1c_ok, _, _ = evaluate_against_printed_range(
        raw_value="5.6", numeric_value=5.6, comparator=None, unit_raw="%", ref_range_raw="< 5.7 %"
    )
    f_a1c_hi, _, _ = evaluate_against_printed_range(
        raw_value="5.7", numeric_value=5.7, comparator=None, unit_raw="%", ref_range_raw="< 5.7 %"
    )
    assert f_a1c_ok is LabFlag.NORMAL
    assert f_a1c_hi is LabFlag.HIGH

    # One-sided lower bound: eGFR 75 vs >= 60 -> NORMAL; 48 vs >= 60 -> LOW
    f_egfr_ok, _, _ = evaluate_against_printed_range(
        raw_value="75",
        numeric_value=75.0,
        comparator=None,
        unit_raw="mL/min/1.73m2",
        ref_range_raw=">= 60",
    )
    f_egfr_lo, _, _ = evaluate_against_printed_range(
        raw_value="48",
        numeric_value=48.0,
        comparator=None,
        unit_raw="mL/min/1.73m2",
        ref_range_raw=">= 60",
    )
    assert f_egfr_ok is LabFlag.NORMAL
    assert f_egfr_lo is LabFlag.LOW

    # Comparator value: TSH <0.05 vs 0.40 - 4.00 -> LOW
    f_tsh, _, _ = evaluate_against_printed_range(
        raw_value="<0.05",
        numeric_value=0.05,
        comparator=Comparator.LT,
        unit_raw="mIU/L",
        ref_range_raw="0.40 - 4.00 mIU/L",
    )
    assert f_tsh is LabFlag.LOW

    # Ambiguous comparator overlapping interval: <10.0 vs 7 - 56 -> INDETERMINATE + warning
    f_amb, _, w_amb = evaluate_against_printed_range(
        raw_value="<10.0",
        numeric_value=10.0,
        comparator=Comparator.LT,
        unit_raw="U/L",
        ref_range_raw="7 - 56 U/L",
    )
    assert f_amb is LabFlag.INDETERMINATE
    assert len(w_amb) >= 1

    # Qualitative: Negative vs Negative -> NORMAL; Positive vs Negative -> ABNORMAL_QUALITATIVE
    f_q_ok, _, _ = evaluate_against_printed_range(
        raw_value="Non-reactive",
        numeric_value=None,
        comparator=None,
        unit_raw=None,
        ref_range_raw="Negative",
    )
    f_q_abn, _, _ = evaluate_against_printed_range(
        raw_value="Positive",
        numeric_value=None,
        comparator=None,
        unit_raw=None,
        ref_range_raw="Negative",
    )
    assert f_q_ok is LabFlag.NORMAL
    assert f_q_abn is LabFlag.ABNORMAL_QUALITATIVE

    # Cross-unit range comparison: Glucose 7.2 mmol/L (~129.7 mg/dL) vs 70 - 99 mg/dL -> HIGH
    f_glu, _, _ = evaluate_against_printed_range(
        raw_value="7.2",
        numeric_value=7.2,
        comparator=None,
        unit_raw="mmol/L",
        ref_range_raw="70 - 99 mg/dL",
        analyte_key="glucose",
    )
    assert f_glu is LabFlag.HIGH


def test_sex_and_age_stratified_ranges_never_guess_missing_demographics() -> None:
    raw_range = "M: 13.5 - 17.5, F: 12.0 - 15.5 g/dL"

    # Value 12.8 g/dL is LOW for M, NORMAL for F, STRATIFIED_AMBIGUOUS when sex is unknown.
    f_m, p_m, _ = evaluate_against_printed_range(
        raw_value="12.8",
        numeric_value=12.8,
        comparator=None,
        unit_raw="g/dL",
        ref_range_raw=raw_range,
        patient_sex="M",
    )
    assert f_m is LabFlag.LOW
    assert p_m is not None and p_m.matched_stratum == "M"

    f_f, p_f, _ = evaluate_against_printed_range(
        raw_value="12.8",
        numeric_value=12.8,
        comparator=None,
        unit_raw="g/dL",
        ref_range_raw=raw_range,
        patient_sex="F",
    )
    assert f_f is LabFlag.NORMAL
    assert p_f is not None and p_f.matched_stratum == "F"

    f_unk, p_unk, w_unk = evaluate_against_printed_range(
        raw_value="12.8",
        numeric_value=12.8,
        comparator=None,
        unit_raw="g/dL",
        ref_range_raw=raw_range,
        patient_sex=None,
    )
    assert f_unk is LabFlag.STRATIFIED_AMBIGUOUS
    assert p_unk is not None and p_unk.matched_stratum is None
    assert len(w_unk) >= 1

    # Age-stratified range check
    p_ped = parse_reference_range("Adult: 3.5 - 5.1, Pediatric: 3.4 - 4.7", patient_age_years=10)
    assert p_ped is not None and p_ped.matched_stratum == "PEDIATRIC"


def test_critical_value_checker_handles_thresholds_and_unit_conversion() -> None:
    checker = CriticalValueChecker()

    # Potassium 6.4 mmol/L -> CRITICAL_HIGH
    k_hi = checker.evaluate(
        numeric_value=6.4, comparator=None, unit_raw="mmol/L", loinc_code="2823-3"
    )
    assert k_hi.is_critical is True
    assert k_hi.flag is LabFlag.CRITICAL_HIGH

    # Potassium 2.3 mEq/L (converted 1:1 to mmol/L) -> CRITICAL_LOW
    k_lo = checker.evaluate(
        numeric_value=2.3, comparator=None, unit_raw="mEq/L", loinc_code="2823-3"
    )
    assert k_lo.is_critical is True
    assert k_lo.flag is LabFlag.CRITICAL_LOW

    # Glucose 2.2 mmol/L (~39.6 mg/dL <= 50 mg/dL) -> CRITICAL_LOW
    glu_lo = checker.evaluate(
        numeric_value=2.2, comparator=None, unit_raw="mmol/L", loinc_code="2345-7"
    )
    assert glu_lo.is_critical is True
    assert glu_lo.flag is LabFlag.CRITICAL_LOW

    # Hemoglobin 65 g/L (6.5 g/dL <= 7.0 g/dL) -> CRITICAL_LOW
    hb_lo = checker.evaluate(
        numeric_value=65.0, comparator=None, unit_raw="g/L", loinc_code="718-7"
    )
    assert hb_lo.is_critical is True
    assert hb_lo.flag is LabFlag.CRITICAL_LOW

    # Platelets 40000 cells/uL (40 K/uL <= 50 K/uL) -> CRITICAL_LOW
    plt_lo = checker.evaluate(
        numeric_value=40000.0, comparator=None, unit_raw="cells/uL", loinc_code="777-3"
    )
    assert plt_lo.is_critical is True
    assert plt_lo.flag is LabFlag.CRITICAL_LOW

    # Normal potassium 4.2 mmol/L -> not critical
    k_ok = checker.evaluate(
        numeric_value=4.2, comparator=None, unit_raw="mmol/L", loinc_code="2823-3"
    )
    assert k_ok.is_critical is False


def test_ocr_flag_mismatch_detection_and_report_safety_flags() -> None:
    # Printed 'H' disagrees with computed NORMAL -> mismatch warning
    mm1, detail1 = check_ocr_flag_mismatch("H", LabFlag.NORMAL)
    assert mm1 is True and detail1 is not None

    # Printed 'L' disagrees with computed HIGH -> mismatch warning
    mm2, _ = check_ocr_flag_mismatch("L", LabFlag.HIGH)
    assert mm2 is True

    # Printed 'HH' matches CRITICAL_HIGH -> no mismatch
    mm3, _ = check_ocr_flag_mismatch("HH", LabFlag.CRITICAL_HIGH)
    assert mm3 is False

    # Missing range does not produce a false OCR mismatch
    mm4, _ = check_ocr_flag_mismatch("H", LabFlag.NO_REFERENCE_RANGE)
    assert mm4 is False

    engine = DeterministicClinicalRulesEngine()
    report = ReportIR(
        document_id="doc-rules-1",
        data_class=DataClass.SYNTHETIC,
        patient_sex="F",
        patient_age_years=54,
        lab_results=[
            LabResult(
                test_name_raw="SGPT (ALT)",
                raw_value="35",
                numeric_value=35.0,
                unit_raw="U/L",
                ref_range_raw="7 - 56",
                printed_flag="H",  # Deliberate OCR mismatch!
            ),
            LabResult(
                test_name_raw="Serum Potassium",
                raw_value="6.4",
                numeric_value=6.4,
                unit_raw="mmol/L",
                ref_range_raw="3.5 - 5.1",
                printed_flag="HH",
            ),
            LabResult(
                test_name_raw="Vitamin B12",
                raw_value="310",
                numeric_value=310.0,
                unit_raw="pg/mL",
                ref_range_raw=None,
            ),
        ],
        findings=[
            ClinicalFinding(
                concept_raw="early hepatic steatosis",
                status=CertaintyStatus.POSSIBLE,
                hedge_phrase="cannot exclude",
            )
        ],
    )

    out = engine.evaluate_report(report)
    assert out.lab_results[0].loinc_code == "1742-6"
    assert out.lab_results[0].computed_flag is LabFlag.NORMAL
    assert out.lab_results[0].ocr_mismatch_warning is True

    assert out.lab_results[1].loinc_code == "2823-3"
    assert out.lab_results[1].computed_flag is LabFlag.CRITICAL_HIGH
    assert out.lab_results[1].is_critical is True
    assert out.lab_results[1].ocr_mismatch_warning is False

    assert out.lab_results[2].loinc_code == "2132-9"
    assert out.lab_results[2].computed_flag is LabFlag.NO_REFERENCE_RANGE

    assert out.safety_flags.has_critical_values is True
    assert "Potassium" in out.safety_flags.critical_items
    assert out.safety_flags.has_ocr_mismatch is True
    assert "Alanine Aminotransferase (ALT)" in out.safety_flags.ocr_mismatch_items
    assert out.safety_flags.has_missing_reference_ranges is True
    assert "Vitamin B12" in out.safety_flags.missing_range_items
    assert out.safety_flags.has_hedged_findings is True
