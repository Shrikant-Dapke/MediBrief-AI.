"""Unit tests for local LOINC/Indian alias matching and medspaCy ConText hedging/negation."""

from __future__ import annotations

from pathlib import Path

import pytest

from medibrief.extract.schemas import CertaintyStatus, ClinicalFinding
from medibrief.terms.context_nlp import ClinicalContextAnalyzer
from medibrief.terms.loinc import LoincRegistry


@pytest.fixture(scope="module")
def loinc_registry() -> LoincRegistry:
    return LoincRegistry()


@pytest.fixture(scope="module")
def context_analyzer() -> ClinicalContextAnalyzer:
    return ClinicalContextAnalyzer()


@pytest.mark.parametrize(
    "raw_name,expected_loinc",
    [
        ("SGPT (ALT)", "1742-6"),
        ("SGPT", "1742-6"),
        ("Alanine Aminotransferase (ALT)", "1742-6"),
        ("SGOT (AST)", "1920-8"),
        ("Sr. Creatinine", "2160-0"),
        ("Serum Creatinine", "2160-0"),
        ("Serum Potassium", "2823-3"),
        ("Potassium (Serum)", "2823-3"),
        ("Haemoglobin", "718-7"),
        ("TLC", "6690-2"),
        ("PCV", "4544-3"),
        ("TSH (Ultra-sensitive)", "3016-3"),
        ("HbA1c", "4548-4"),
        ("FBS", "1558-6"),
        ("PPBS", "1521-4"),
        ("Vitamin B12", "2132-9"),
        ("Vit. B12", "2132-9"),
        ("Total Bilirubin", "1975-2"),
        ("eGFR", "33914-3"),
    ],
)
def test_loinc_resolves_us_and_indian_lab_aliases(
    loinc_registry: LoincRegistry,
    raw_name: str,
    expected_loinc: str,
) -> None:
    match = loinc_registry.resolve(raw_name)
    assert match is not None
    assert match.loinc_code == expected_loinc
    assert match.confidence >= 0.95


def test_loinc_rapidfuzz_handles_ocr_typos_and_optional_csv_loader(tmp_path: Path) -> None:
    reg = LoincRegistry()
    # Slight OCR typo resolved via rapidfuzz
    typo_match = reg.resolve("Haemoglobn")
    assert typo_match is not None
    assert typo_match.loinc_code == "718-7"
    assert typo_match.matched_via == "rapidfuzz"

    # Unrelated non-medical string returns None
    assert reg.resolve("Hospital Parking Receipt") is None

    # Optional user-provided Regenstrief LOINC CSV ingestion (never committed to Git)
    csv_path = tmp_path / "LoincTableCore.csv"
    csv_path.write_text(
        "LOINC_NUM,COMPONENT,SHORTNAME,LONG_COMMON_NAME,CLASS\n"
        "99999-1,Synthetic Biomarker X,SynBioX,Synthetic Biomarker X [Mass/volume] in Serum,CHEM\n",
        encoding="utf-8",
    )
    reg_extra = LoincRegistry(extra_loinc_csv=csv_path)
    extra_match = reg_extra.resolve("SynBioX")
    assert extra_match is not None
    assert extra_match.loinc_code == "99999-1"


def test_medspacy_context_preserves_hedging_negation_and_clause_boundaries(
    context_analyzer: ClinicalContextAnalyzer,
) -> None:
    report_text = (
        "IMPRESSION: Mildly elevated ALT and Total Bilirubin; cannot exclude early hepatic "
        "steatosis or benign Gilbert syndrome. History notes possible Hashimoto thyroiditis; "
        "no evidence of Graves disease or Crohn disease. Status post cholecystectomy."
    )

    # Deliberately supply overconfident LLM `PRESENT` assertions to prove medspaCy ConText
    # overrides them safely back to POSSIBLE / ABSENT / PAST (SAFE-03).
    draft_findings = [
        ClinicalFinding(concept_raw="early hepatic steatosis", status=CertaintyStatus.PRESENT),
        ClinicalFinding(concept_raw="Gilbert syndrome", status=CertaintyStatus.PRESENT),
        ClinicalFinding(concept_raw="Hashimoto thyroiditis", status=CertaintyStatus.PRESENT),
        ClinicalFinding(concept_raw="Graves disease", status=CertaintyStatus.PRESENT),
        ClinicalFinding(concept_raw="Crohn disease", status=CertaintyStatus.PRESENT),
        ClinicalFinding(concept_raw="cholecystectomy", status=CertaintyStatus.PRESENT),
        ClinicalFinding(concept_raw="elevated ALT", status=CertaintyStatus.PRESENT),
    ]

    enriched = context_analyzer.enrich_findings(report_text, draft_findings)
    by_name = {f.concept_raw: f for f in enriched}

    assert by_name["early hepatic steatosis"].status is CertaintyStatus.POSSIBLE
    assert by_name["early hepatic steatosis"].hedge_phrase is not None
    assert "cannot exclude" in by_name["early hepatic steatosis"].hedge_phrase.lower()
    assert by_name["early hepatic steatosis"].context_engine == "medspacy_context"

    assert by_name["Gilbert syndrome"].status is CertaintyStatus.POSSIBLE
    assert by_name["Hashimoto thyroiditis"].status is CertaintyStatus.POSSIBLE

    # Semicolon clause boundary isolates negation from earlier "possible" modifier.
    assert by_name["Graves disease"].status is CertaintyStatus.ABSENT
    assert by_name["Graves disease"].hedge_phrase is None
    assert by_name["Graves disease"].negation_phrase is not None
    assert "no evidence" in by_name["Graves disease"].negation_phrase.lower()

    assert by_name["Crohn disease"].status is CertaintyStatus.ABSENT
    assert by_name["cholecystectomy"].status is CertaintyStatus.PAST
    assert by_name["elevated ALT"].status is CertaintyStatus.PRESENT


def test_medspacy_context_handles_conditional_and_never_weakens_grounded_llm_hedge(
    context_analyzer: ClinicalContextAnalyzer,
) -> None:
    text = "Recommend repeat imaging if persistent; suggestive of mild fatty infiltration."
    findings = [
        ClinicalFinding(concept_raw="mild fatty infiltration", status=CertaintyStatus.PRESENT),
        ClinicalFinding(concept_raw="repeat imaging", status=CertaintyStatus.PRESENT),
    ]
    enriched = context_analyzer.enrich_findings(text, findings)
    by_name = {f.concept_raw: f for f in enriched}

    assert by_name["mild fatty infiltration"].status is CertaintyStatus.POSSIBLE
    assert by_name["mild fatty infiltration"].hedge_phrase is not None
    assert "suggestive of" in by_name["mild fatty infiltration"].hedge_phrase.lower()
    assert by_name["repeat imaging"].status is CertaintyStatus.CONDITIONAL
