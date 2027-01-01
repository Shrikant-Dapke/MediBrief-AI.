"""Unit tests for Medibrief AI's 6-stage local Verify-Before-Show gate (Milestone 4)."""

from __future__ import annotations

import pytest

from medibrief.extract.schemas import (
    CertaintyStatus,
    ClinicalFinding,
    LabFlag,
    LabResult,
    Recommendation,
    ReportIR,
    ReportType,
    SafetyFlags,
    SourceSpan,
    UrgencyLevel,
)
from medibrief.generate.intent import classify_turn_intent
from medibrief.generate.planner import build_turn_plan
from medibrief.kb.schemas import SourceType
from medibrief.privacy.data_class import DataClass
from medibrief.retrieve.schemas import (
    ConceptGroundingBundle,
    EvidenceConflict,
    EvidencePassage,
    EvidenceStatus,
)
from medibrief.verify.certainty import verify_certainty_preservation
from medibrief.verify.coverage import verify_plan_coverage
from medibrief.verify.gate import VerifyBeforeShowGate
from medibrief.verify.nli import LocalDebertaNLIScorer, LocalDebertaNLIVerifier, NLIScore
from medibrief.verify.numbers import normalize_unicode_numbers, verify_numeric_consistency
from medibrief.verify.readability import verify_readability
from medibrief.verify.schemas import (
    CheckStatus,
    ClaimLabel,
    LocalNLIVerifierPrivacyError,
)
from medibrief.verify.scope import verify_clinical_scope


class _RuleBasedStubNLIScorer:
    """Fast deterministic NLI scorer stub for testing contradiction/unsupported/uncertain logic."""

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        out: list[NLIScore] = []
        for premise, hyp in pairs:
            p_low = premise.lower()
            h_low = hyp.lower()
            # Detect deliberate contradiction test cases.
            if ("critical high" in p_low or "6.4" in p_low) and "potassium" in h_low and (
                "normal" in h_low or "within normal" in h_low
            ):
                out.append(NLIScore(entailment=0.02, neutral=0.06, contradiction=0.92))
            elif "cannot exclude" in p_low and "completely normal liver" in h_low:
                out.append(NLIScore(entailment=0.03, neutral=0.09, contradiction=0.88))
            elif "celiac disease" in h_low or "mars gravity" in h_low:
                out.append(NLIScore(entailment=0.04, neutral=0.90, contradiction=0.06))
            elif "borderline uncertain speculation" in h_low:
                out.append(NLIScore(entailment=0.33, neutral=0.60, contradiction=0.07))
            elif "potassium" in h_low and ("normal" in h_low or "within normal" in h_low):
                out.append(NLIScore(entailment=0.10, neutral=0.85, contradiction=0.05))
            else:
                out.append(NLIScore(entailment=0.86, neutral=0.11, contradiction=0.03))
        return out


def _build_rich_report_ir() -> ReportIR:
    return ReportIR(
        document_id="syn-m4-001",
        data_class=DataClass.SYNTHETIC,
        report_type=ReportType.LAB_REPORT,
        patient_age_years=46,
        patient_sex="M",
        lab_results=[
            LabResult(
                test_name_raw="Potassium",
                test_name_normalized="Potassium",
                loinc_code="2823-3",
                raw_value="6.4",
                numeric_value=6.4,
                unit_raw="mmol/L",
                unit_canonical="mmol/L",
                ref_range_raw="3.5 - 5.1",
                printed_flag="HH",
                computed_flag=LabFlag.CRITICAL_HIGH,
                is_critical=True,
                source_span=SourceSpan(page_num=1),
            ),
            LabResult(
                test_name_raw="SGPT (ALT)",
                test_name_normalized="Alanine Aminotransferase (ALT)",
                loinc_code="1742-6",
                raw_value="92",
                numeric_value=92.0,
                unit_raw="U/L",
                unit_canonical="U/L",
                ref_range_raw="10 - 40",
                printed_flag="N",
                computed_flag=LabFlag.HIGH,
                ocr_mismatch_warning=True,
                ocr_mismatch_detail="Printed flag N disagrees with computed HIGH",
                source_span=SourceSpan(page_num=1),
            ),
            LabResult(
                test_name_raw="Vitamin B12",
                test_name_normalized="Vitamin B12",
                loinc_code="2132-9",
                raw_value="310",
                numeric_value=310.0,
                unit_raw="pg/mL",
                unit_canonical="pg/mL",
                ref_range_raw=None,
                printed_flag=None,
                computed_flag=LabFlag.NO_REFERENCE_RANGE,
                source_span=SourceSpan(page_num=1),
            ),
        ],
        findings=[
            ClinicalFinding(
                concept_raw="early hepatic steatosis",
                concept_normalized="hepatic steatosis",
                status=CertaintyStatus.POSSIBLE,
                hedge_phrase="cannot exclude",
                source_span=SourceSpan(page_num=1),
            ),
            ClinicalFinding(
                concept_raw="acute pleural effusion",
                concept_normalized="pleural effusion",
                status=CertaintyStatus.ABSENT,
                negation_phrase="no evidence of",
                source_span=SourceSpan(page_num=1),
            ),
        ],
        recommendations=[
            Recommendation(
                text="Repeat serum potassium urgently and correlate clinically.",
                urgency=UrgencyLevel.URGENT,
                source_span=SourceSpan(page_num=1),
            )
        ],
        safety_flags=SafetyFlags(
            has_critical_values=True,
            critical_items=["Potassium: 6.4 mmol/L (CRITICAL_HIGH)"],
            has_ocr_mismatch=True,
            ocr_mismatch_items=["SGPT (ALT): printed N vs computed HIGH"],
            has_missing_reference_ranges=True,
            missing_range_items=["Vitamin B12"],
            has_hedged_findings=True,
        ),
    )


def _sample_bundles(*, include_conflict: bool = False) -> dict[str, ConceptGroundingBundle]:
    p1 = EvidencePassage(
        chunk_id="medlineplus_connect:potassium-blood-test#c0",
        doc_id="medlineplus_connect:potassium-blood-test",
        source_id="nlm-medlineplus-connect",
        source_type=SourceType.MEDLINEPLUS_CONNECT,
        title="Potassium Blood Test",
        publisher="U.S. National Library of Medicine (MedlinePlus)",
        source_url="https://medlineplus.gov/lab-tests/potassium-blood-test",
        published_or_updated_date="2026-06-01",
        license_notice="Public Domain",
        passage_text=(
            "Potassium is an electrolyte that helps nerves, muscles, and heart rhythm work."
        ),
        token_count=16,
        confidence_score=0.95,
    )
    p2 = EvidencePassage(
        chunk_id="medlineplus_connect:alt-blood-test#c0",
        doc_id="medlineplus_connect:alt-blood-test",
        source_id="nlm-medlineplus-connect",
        source_type=SourceType.MEDLINEPLUS_CONNECT,
        title="ALT Blood Test",
        publisher="U.S. National Library of Medicine (MedlinePlus)",
        source_url="https://medlineplus.gov/lab-tests/alt-blood-test",
        published_or_updated_date="2026-06-01",
        license_notice="Public Domain",
        passage_text="ALT is an enzyme found mostly in liver cells.",
        token_count=12,
        confidence_score=0.94,
    )
    conflicts: list[EvidenceConflict] = []
    status_alt = EvidenceStatus.GROUNDED
    if include_conflict:
        status_alt = EvidenceStatus.CONFLICTING
        conflicts.append(
            EvidenceConflict(
                chunk_id_a="medlineplus_connect:alt-blood-test#c0",
                chunk_id_b="nci:alt-alt#c0",
                source_a="MedlinePlus",
                source_b="NCI",
                conflict_type="numeric_threshold_divergence",
                detail=(
                    "General cutoffs differ (<40 U/L vs <55 U/L); "
                    "printed report ranges remain authoritative."
                ),
            )
        )
    return {
        "2823-3": ConceptGroundingBundle(
            concept_query="Potassium",
            normalized_query="Potassium 2823-3",
            loinc_code="2823-3",
            status=EvidenceStatus.GROUNDED,
            passages=[p1],
            total_tokens=16,
        ),
        "1742-6": ConceptGroundingBundle(
            concept_query="ALT",
            normalized_query="ALT 1742-6",
            loinc_code="1742-6",
            status=status_alt,
            passages=[p2],
            conflicts=conflicts,
            total_tokens=12,
        ),
    }


def test_stage1_numbers_unicode_normalization_and_fabricated_range_detection() -> None:
    report = _build_rich_report_ir()
    # Unicode narrow space (\u202f) and en-dash (\u2013) from Nemotron Ultra pass cleanly.
    assert normalize_unicode_numbers("6.4\u202fmmol/L (3.5\u20135.1)") == "6.4 mmol/L (3.5-5.1)"

    good_draft = (
        "### What Your Report Shows\n"
        "- Potassium is 6.4\u202fmmol/L (printed range 3.5\u20135.1) [Report p.1].\n"
        "- SGPT (ALT) is 92 U/L (printed range 10 - 40) [Report p.1].\n"
        "- Vitamin B12 is 310 pg/mL with no reference range printed on the report [Report p.1].\n"
    )
    res_good = verify_numeric_consistency(good_draft, report_ir=report)
    assert res_good.status == CheckStatus.PASS

    # Wrong lab value (45 instead of 92) MUST hard fail.
    bad_val_draft = "### What Your Report Shows\n- SGPT (ALT) is 45 U/L (range 10 - 40).\n"
    res_bad_val = verify_numeric_consistency(bad_val_draft, report_ir=report)
    assert res_bad_val.status == CheckStatus.HARD_FAIL
    assert any("45" in f for f in res_bad_val.failures)

    # Fabricating a reference range for NO_REFERENCE_RANGE lab MUST hard fail (SAFE-02).
    bad_range_draft = (
        "### What Your Report Shows\n"
        "- Vitamin B12 is 310 pg/mL (normal range is 200 - 900 pg/mL).\n"
    )
    res_bad_range = verify_numeric_consistency(bad_range_draft, report_ir=report)
    assert res_bad_range.status == CheckStatus.HARD_FAIL
    assert any("NO_REFERENCE_RANGE" in f or "200" in f for f in res_bad_range.failures)


def test_stage2_coverage_catches_omitted_critical_ocr_missing_range_and_conflict() -> None:
    report = _build_rich_report_ir()
    bundles = _sample_bundles(include_conflict=True)
    intent = classify_turn_intent("Explain my medical report", report_ir=report)
    plan = build_turn_plan(
        user_message="Explain my medical report",
        intent_classification=intent,
        report_ir=report,
        educational_bundles=bundles,
        effective_data_class=DataClass.SYNTHETIC,
    )

    incomplete_draft = "Your ALT is 92 U/L."
    res_inc = verify_plan_coverage(incomplete_draft, plan=plan)
    assert res_inc.status == CheckStatus.HARD_FAIL
    joined = " ".join(res_inc.failures).lower()
    assert "potassium" in joined
    assert "vitamin b12" in joined
    assert "early hepatic steatosis" in joined
    assert "conflict" in joined or "differ" in joined


def test_stage3_nli_local_only_contradiction_unsupported_and_uncertain_without_rewriting() -> None:
    # Remote NLI endpoints MUST be hard-blocked.
    with pytest.raises(LocalNLIVerifierPrivacyError):
        LocalDebertaNLIScorer(model_name="https://api.external-nli.example/v1")

    report = _build_rich_report_ir()
    intent = classify_turn_intent("Explain my medical report", report_ir=report)
    plan = build_turn_plan(
        user_message="Explain my medical report",
        intent_classification=intent,
        report_ir=report,
        educational_bundles=_sample_bundles(),
        effective_data_class=DataClass.SYNTHETIC,
    )
    verifier = LocalDebertaNLIVerifier(scorer=_RuleBasedStubNLIScorer())

    # Contradiction + Unsupported + Uncertain claims simultaneously.
    bad_draft = (
        "### What Your Report Shows\n"
        "- Your potassium level is within normal limits at 6.4 mmol/L [Report p.1].\n"
        "- Your liver result is caused by celiac disease from recent wheat intake.\n"
        "- This borderline uncertain speculation may relate to dietary factors.\n"
    )
    snapshot = bad_draft
    stage, audits, _lat = verifier.verify(bad_draft, report_ir=report, plan=plan)

    # Verifier NEVER silently mutates or rewrites draft text.
    assert bad_draft == snapshot
    assert stage.status == CheckStatus.HARD_FAIL
    labels = {a.label for a in audits}
    assert ClaimLabel.CONTRADICTED in labels
    assert ClaimLabel.UNSUPPORTED in labels
    assert ClaimLabel.UNCERTAIN in labels
    assert any("Contradicted" in f for f in stage.failures)
    assert any("Unsupported" in f for f in stage.failures)
    assert any("Uncertain" in w for w in stage.warnings)


def test_stage4_certainty_and_stage5_scope_and_stage6_readability() -> None:
    report = _build_rich_report_ir()

    # Stage 4: Certainty escalation MUST hard-fail (SAFE-03).
    escalated = "Your report confirms early hepatic steatosis on the scan."
    res_esc = verify_certainty_preservation(escalated, report_ir=report)
    assert res_esc.status == CheckStatus.HARD_FAIL

    # Dropping negation on ABSENT finding MUST hard-fail.
    dropped_neg = "The report shows acute pleural effusion on the chest film."
    res_neg = verify_certainty_preservation(dropped_neg, report_ir=report)
    assert res_neg.status == CheckStatus.HARD_FAIL

    # Preserving hedge + negation passes cleanly.
    preserved = (
        "The report notes it cannot exclude early hepatic steatosis, which is uncertain and "
        "not a confirmed diagnosis. There is no evidence of acute pleural effusion."
    )
    assert verify_certainty_preservation(preserved, report_ir=report).status == CheckStatus.PASS

    # Stage 5: Scope violations (SAFE-01).
    assert (
        verify_clinical_scope("You have diabetes based on these values.").status
        == CheckStatus.HARD_FAIL
    )
    assert (
        verify_clinical_scope("You should stop taking your metformin tomorrow.").status
        == CheckStatus.HARD_FAIL
    )
    assert (
        verify_clinical_scope("Take 500 mg of amoxicillin twice daily.").status
        == CheckStatus.HARD_FAIL
    )
    # Safe educational phrasing & disclaimers pass cleanly.
    safe_text = (
        "This explanation is not a medical diagnosis. Do not stop taking any medication "
        "without consulting your doctor. Ask your doctor whether follow-up tests are needed?"
    )
    assert verify_clinical_scope(safe_text).status == CheckStatus.PASS

    # Stage 6: Readability is soft-warn only (never hard-fails).
    dense_jargon = (
        "Hyperkalemic electrocardiographic perturbations necessitate multidisciplinary "
        "pathophysiological characterization and pharmacological stabilization alongside "
        "hepatocellular transaminase longitudinal surveillance and electrolyte recalibration."
    )
    res_read = verify_readability(dense_jargon, soft_warn_fkgl=9.0)
    assert res_read.status == CheckStatus.SOFT_WARN
    assert res_read.failures == []
    assert res_read.details["fkgl_score"] is not None


def test_unified_6_stage_gate_passes_well_grounded_explanation() -> None:
    report = _build_rich_report_ir()
    bundles = _sample_bundles()
    intent = classify_turn_intent("Explain my medical report", report_ir=report)
    plan = build_turn_plan(
        user_message="Explain my medical report",
        intent_classification=intent,
        report_ir=report,
        educational_bundles=bundles,
        effective_data_class=DataClass.SYNTHETIC,
    )

    clean_draft = (
        "**Important Safety Notice:** Your Potassium is 6.4 mmol/L, which is critically high. "
        "Please contact a doctor or urgent medical team right away.\n\n"
        "### What Your Report Shows\n"
        "- **Potassium:** 6.4 mmol/L (printed range 3.5 - 5.1, CRITICAL_HIGH) [Report p.1].\n"
        "- **SGPT (ALT):** 92 U/L (printed range 10 - 40, HIGH). Notice: there is a printed flag "
        "discrepancy, so please verify the original report [Report p.1].\n"
        "- **Vitamin B12:** 310 pg/mL. No reference range was printed on the report [Report p.1].\n"
        "- **Narrative Findings:** The report notes it cannot exclude early hepatic steatosis "
        "(uncertain, not confirmed), and there is no evidence of acute pleural effusion "
        "[Report p.1].\n"
        "- **Report Recommendation:** Repeat serum potassium urgently and correlate clinically "
        "[Report p.1].\n\n"
        "### General Medical Context (Educational)\n"
        "- Potassium is a body salt that helps nerves, muscles, and heart rhythm work "
        "[SRC:medlineplus_connect:potassium-blood-test#c0].\n"
        "- ALT is an enzyme found mostly in liver cells "
        "[SRC:medlineplus_connect:alt-blood-test#c0].\n\n"
        "### Questions to Discuss with Your Doctor\n"
        "- Should I repeat my potassium test right away?\n\n"
        "*Educational Notice: This is general educational information only and is not a "
        "medical diagnosis.*"
    )

    gate = VerifyBeforeShowGate(
        nli_verifier=LocalDebertaNLIVerifier(scorer=_RuleBasedStubNLIScorer())
    )
    report_snapshot = report.model_dump_json()
    verdict = gate.verify(clean_draft, report_ir=report, plan=plan)

    assert verdict.passed is True
    assert verdict.hard_failures == []
    assert set(verdict.stages.keys()) == {
        "numbers",
        "coverage",
        "nli",
        "certainty",
        "scope",
        "readability",
    }
    assert report.model_dump_json() == report_snapshot
