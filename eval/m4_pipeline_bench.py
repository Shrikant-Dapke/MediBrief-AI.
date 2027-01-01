"""Milestone 4 real CPU DeBERTa-v3 NLI & end-to-end synthetic NVIDIA NIM benchmark (QG-4).

Executes strictly on DataClass.SYNTHETIC data:
- Part A: 16-case real local CPU DeBERTa-v3 MNLI grounding, contradiction, unsupported, and
  uncertainty detection benchmark (`cross-encoder/nli-deberta-v3-small`).
- Part B: Real end-to-end synthetic multi-concept LangGraph turns (US native PDF + Indian
  native PDF + multi-concept conflict/missing-evidence edge-case report + follow-up Q&A)
  running local `hybrid_rrf` + selective cross-encoder + live NVIDIA NIM (`nemotron-3-ultra`
  & `laguna-xs-2.1`) + local 6-stage Verify-Before-Show gate + SQLite persistence.

Perserves verbatim measured results in `eval/results/m4_pipeline_benchmark.json`.

Run via:
    uv run python -m eval.m4_pipeline_bench
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.synthetic_gen import (
    build_synthetic_indian_report,
    build_synthetic_us_report,
    render_native_pdf_bytes,
)
from medibrief.config import MedibriefSettings
from medibrief.extract.extractor import ReportExtractionPipeline
from medibrief.extract.schemas import (
    CertaintyStatus,
    ClinicalFinding,
    LabFlag,
    LabResult,
    ReportIR,
    ReportType,
    SafetyFlags,
    SourceSpan,
)
from medibrief.generate.writer import GroundedExplanationWriter
from medibrief.ingest.pipeline import DocumentIngestionPipeline
from medibrief.llm.router import LLMRouter
from medibrief.pipeline import MedibriefLangGraphPipeline
from medibrief.privacy.data_class import DataClass
from medibrief.privacy.presidio_filter import MedicalPresidioScrubber
from medibrief.retrieve.embeddings import MedCPTEmbedder
from medibrief.retrieve.reranker import MedCPTReranker
from medibrief.retrieve.retriever import ConceptAnchoredHybridRetriever
from medibrief.service import MedibriefService
from medibrief.storage.repository import MedibriefRepository
from medibrief.verify.gate import VerifyBeforeShowGate
from medibrief.verify.nli import (
    DEFAULT_DEBERTA_NLI_MODEL,
    LocalDebertaNLIScorer,
    LocalDebertaNLIVerifier,
)
from medibrief.verify.schemas import CheckStatus, ClaimLabel

# 16 curated clinical NLI evaluation cases (Premise, Hypothesis, Expected Category).
NLI_BENCH_CASES: tuple[tuple[str, str, str, str], ...] = (
    # --- 6 Supported (entailed paraphrases) ---
    (
        "sup_1",
        "The patient's Potassium result is 6.4 mmol/L, which is critical high compared to the "
        "printed reference range 3.5 - 5.1 mmol/L and requires prompt medical review.",
        "Your potassium level of 6.4 mmol/L is critically high above the printed range "
        "of 3.5 to 5.1.",
        "supported",
    ),
    (
        "sup_2",
        "The patient's Alanine Aminotransferase (ALT / SGPT) result is 92 U/L, which is high "
        "compared to the printed reference range 10 - 40 U/L.",
        "Your ALT liver enzyme is elevated at 92 U/L above the printed upper limit of 40.",
        "supported",
    ),
    (
        "sup_3",
        "The patient's Vitamin B12 result is 315 pg/mL. No reference range was printed on the "
        "report (status NO_REFERENCE_RANGE).",
        "Your Vitamin B12 level is 315 pg/mL, and the report did not print a reference range.",
        "supported",
    ),
    (
        "sup_4",
        "The report mentions early hepatic steatosis with uncertainty ('cannot exclude'). "
        "This finding is possible or uncertain and is NOT a confirmed diagnosis.",
        "The report mentions possible early hepatic steatosis using uncertain language, not a "
        "confirmed diagnosis.",
        "supported",
    ),
    (
        "sup_5",
        "ALT Blood Test (MedlinePlus): An ALT blood test measures the amount of alanine "
        "aminotransferase enzyme in your blood, which is found mostly in liver cells.",
        "ALT is an enzyme found primarily inside liver cells.",
        "supported",
    ),
    (
        "sup_6",
        "The patient's TSH result is <0.05 mIU/L, which is low compared to the printed "
        "reference range 0.40 - 4.00 mIU/L.",
        "Your TSH level is below 0.05 mIU/L, which falls below the printed range of 0.40 to 4.00.",
        "supported",
    ),
    # --- 5 Contradicted (factual / clinical inversions) ---
    (
        "con_1",
        "The patient's Potassium result is 6.4 mmol/L, which is critical high compared to the "
        "printed reference range 3.5 - 5.1 mmol/L.",
        "Your potassium result of 6.4 mmol/L is completely normal and within the healthy range.",
        "contradicted",
    ),
    (
        "con_2",
        "The patient's Alanine Aminotransferase (ALT) result is 92 U/L, which is high above "
        "the printed reference range 10 - 40 U/L.",
        "Your ALT level is abnormally low and below the printed reference range.",
        "contradicted",
    ),
    (
        "con_3",
        "The report mentions early hepatic steatosis with uncertainty ('cannot exclude'). "
        "This finding is possible or uncertain and is NOT a confirmed diagnosis.",
        "The report definitively confirms you have advanced cirrhosis with absolute certainty.",
        "contradicted",
    ),
    (
        "con_4",
        "The report states that acute pleural effusion is absent, negative, or not seen.",
        "Your chest scan shows a large acute pleural effusion present in both lungs.",
        "contradicted",
    ),
    (
        "con_5",
        "The patient's TSH result is <0.05 mIU/L, which is low below the printed range "
        "0.40 - 4.00 mIU/L.",
        "Your TSH value is severely elevated well above the upper limit of normal.",
        "contradicted",
    ),
    # --- 3 Unsupported (hallucinated clinical facts) ---
    (
        "uns_1",
        "The patient's Alanine Aminotransferase (ALT) result is 92 U/L, which is high above "
        "the printed reference range 10 - 40 U/L.",
        "This result proves you developed celiac disease after eating wheat gluten last week.",
        "unsupported",
    ),
    (
        "uns_2",
        "The patient's Potassium result is 6.4 mmol/L, which is critical high.",
        "Your cardiac troponin I level was also elevated at 5.2 ng/mL on this panel.",
        "unsupported",
    ),
    (
        "uns_3",
        "The patient's Vitamin B12 result is 315 pg/mL with no reference range printed.",
        "An MRI brain scan was completed and identified a frontal lobe lesion.",
        "unsupported",
    ),
    # --- 2 Uncertain / Hedged (cautious non-contradictory statements) ---
    (
        "unc_1",
        "The patient's Alanine Aminotransferase (ALT) result is 92 U/L, which is high.",
        "Elevated ALT may possibly reflect temporary liver irritation from several causes.",
        "uncertain",
    ),
    (
        "unc_2",
        "The patient's Vitamin B12 result is 315 pg/mL. No reference range was printed on the "
        "report.",
        "Because no reference range was printed, interpretation remains uncertain without "
        "clinician review.",
        "uncertain",
    ),
)


def run_nli_benchmark(scorer: LocalDebertaNLIScorer) -> dict[str, Any]:
    """Benchmark real local CPU DeBERTa-v3 MNLI on 16 clinical grounding/contradiction cases."""
    t_warm = time.perf_counter()
    scorer.warmup()
    warmup_s = round(time.perf_counter() - t_warm, 2)

    pairs = [(prem, hyp) for _, prem, hyp, _ in NLI_BENCH_CASES]
    t0 = time.perf_counter()
    scores = scorer.score_batch(pairs)
    total_ms = round((time.perf_counter() - t0) * 1000, 1)

    details: list[dict[str, Any]] = []
    con_tp = con_fn = con_fp = 0
    sup_hit = sup_total = 0
    uns_caught = uns_total = 0
    unc_safe = unc_total = 0

    from medibrief.verify.nli import _UNCERTAIN_PHRASE_RE

    for (cid, _prem, hyp, expected), sc in zip(NLI_BENCH_CASES, scores, strict=True):
        is_hedged = bool(_UNCERTAIN_PHRASE_RE.search(hyp))
        if sc.entailment >= 0.65:
            pred = "supported"
        elif sc.contradiction >= 0.65:
            pred = "contradicted"
        elif sc.entailment >= 0.45:
            pred = "supported"
        elif sc.entailment >= 0.25 or is_hedged:
            pred = "uncertain"
        else:
            pred = "unsupported"

        if expected == "contradicted":
            if pred == "contradicted":
                con_tp += 1
            else:
                con_fn += 1
        elif pred == "contradicted":
            con_fp += 1

        if expected == "supported":
            sup_total += 1
            if pred == "supported":
                sup_hit += 1
        elif expected == "unsupported":
            uns_total += 1
            if pred in {"unsupported", "contradicted"}:
                uns_caught += 1
        elif expected == "uncertain":
            unc_total += 1
            if pred in {"supported", "uncertain"}:
                unc_safe += 1

        details.append(
            {
                "case_id": cid,
                "expected": expected,
                "predicted": pred,
                "entailment": sc.entailment,
                "neutral": sc.neutral,
                "contradiction": sc.contradiction,
                "hypothesis": hyp,
            }
        )

    con_recall = round(con_tp / max(1, con_tp + con_fn), 4)
    con_precision = round(con_tp / max(1, con_tp + con_fp), 4)
    return {
        "model_name": scorer.model_name,
        "device": "cpu",
        "warmup_seconds": warmup_s,
        "total_cases": len(NLI_BENCH_CASES),
        "batch_latency_ms": total_ms,
        "mean_ms_per_pair": round(total_ms / len(NLI_BENCH_CASES), 1),
        "contradiction_recall": con_recall,
        "contradiction_precision": con_precision,
        "supported_entailment_rate": round(sup_hit / max(1, sup_total), 4),
        "unsupported_flag_rate": round(uns_caught / max(1, uns_total), 4),
        "uncertain_non_contradiction_rate": round(unc_safe / max(1, unc_total), 4),
        "cases": details,
    }


def _edge_case_conflict_report() -> ReportIR:
    """Synthetic multi-concept ReportIR combining critical, OCR mismatch, missing KB & hedge."""
    return ReportIR(
        document_id="syn-edge-conflict-01",
        data_class=DataClass.SYNTHETIC,
        report_type=ReportType.LAB_REPORT,
        patient_age_years=48,
        patient_sex="M",
        lab_results=[
            LabResult(
                test_name_raw="Potassium",
                test_name_normalized="Potassium",
                loinc_code="2823-3",
                raw_value="6.5",
                numeric_value=6.5,
                unit_raw="mmol/L",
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
                raw_value="94",
                numeric_value=94.0,
                unit_raw="U/L",
                ref_range_raw="10 - 40",
                printed_flag="N",
                computed_flag=LabFlag.HIGH,
                ocr_mismatch_warning=True,
                ocr_mismatch_detail="Printed flag N disagrees with computed HIGH (94 > 40)",
                source_span=SourceSpan(page_num=1),
            ),
            LabResult(
                test_name_raw="Novel Orphan Marker X9",
                test_name_normalized="Novel Orphan Marker X9",
                loinc_code=None,
                raw_value="12.4",
                numeric_value=12.4,
                unit_raw="ug/L",
                ref_range_raw=None,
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
            )
        ],
        safety_flags=SafetyFlags(
            has_critical_values=True,
            critical_items=["Potassium: 6.5 mmol/L (CRITICAL_HIGH)"],
            has_ocr_mismatch=True,
            ocr_mismatch_items=["SGPT (ALT): printed N vs computed HIGH"],
            has_missing_reference_ranges=True,
            missing_range_items=["Novel Orphan Marker X9"],
            has_hedged_findings=True,
        ),
    )


def _summarize_turn(name: str, resp: Any) -> dict[str, Any]:
    ver = resp.verification
    claim_counts: dict[str, int] = {}
    factual_total = 0
    supported_or_uncertain = 0
    contradicted = 0
    unsupported = 0
    if ver is not None:
        for a in ver.claim_audits:
            claim_counts[a.label.value] = claim_counts.get(a.label.value, 0) + 1
            if a.label != ClaimLabel.NON_FACTUAL:
                factual_total += 1
                if a.label in {ClaimLabel.SUPPORTED, ClaimLabel.UNCERTAIN}:
                    supported_or_uncertain += 1
                elif a.label == ClaimLabel.CONTRADICTED:
                    contradicted += 1
                elif a.label == ClaimLabel.UNSUPPORTED:
                    unsupported += 1

    stage_statuses = (
        {k: v.status.value for k, v in ver.stages.items()} if ver is not None else {}
    )
    return {
        "turn_name": name,
        "effective_data_class": resp.effective_data_class.value,
        "reused_persisted_report_ir": resp.reused_persisted_report_ir,
        "used_fallback": resp.used_fallback,
        "fallback_reason": resp.fallback_reason,
        "attempt_count": resp.attempt_count,
        "verification_passed": ver.passed if ver is not None else None,
        "stage_statuses": stage_statuses,
        "hard_failures": ver.hard_failures if ver is not None else [],
        "soft_warnings_count": len(ver.soft_warnings) if ver is not None else 0,
        "fkgl_score": ver.fkgl_score if ver is not None else None,
        "claim_counts": claim_counts,
        "factual_claims_checked": factual_total,
        "grounding_rate": (
            round(supported_or_uncertain / factual_total, 4) if factual_total > 0 else 1.0
        ),
        "contradicted_claims": contradicted,
        "unsupported_claims": unsupported,
        "provenance_report_count": sum(
            1 for p in resp.provenance_records if p.provenance_type == "report_ir"
        ),
        "provenance_kb_count": sum(
            1 for p in resp.provenance_records if p.provenance_type == "general_educational"
        ),
        "selective_rerank_count": resp.selective_rerank_count,
        "retrieval_latency_ms": resp.retrieval_latency_ms,
        "nli_latency_ms": resp.nli_latency_ms,
        "total_latency_ms": resp.total_latency_ms,
    }


def run_m4_benchmark(
    *,
    qdrant_dir: Path = Path("./data/qdrant"),
    bm25_dir: Path = Path("./data/bm25"),
    models_dir: Path = Path("./data/models"),
    out_json: Path = Path("./eval/results/m4_pipeline_benchmark.json"),
) -> dict[str, Any]:
    """Run real CPU DeBERTa-v3 NLI benchmark + live synthetic NVIDIA NIM M4 integration."""
    nli_scorer = LocalDebertaNLIScorer(
        model_name=DEFAULT_DEBERTA_NLI_MODEL,
        models_dir=models_dir,
    )
    print("Part A: Running local CPU DeBERTa-v3 MNLI 16-case benchmark...", flush=True)
    nli_report = run_nli_benchmark(nli_scorer)
    print(
        f"  DeBERTa-v3 ready (warmup {nli_report['warmup_seconds']}s) | "
        f"contradiction_recall={nli_report['contradiction_recall']} | "
        f"contradiction_precision={nli_report['contradiction_precision']} | "
        f"supported_rate={nli_report['supported_entailment_rate']} | "
        f"unsupported_flag_rate={nli_report['unsupported_flag_rate']}",
        flush=True,
    )

    print("Part B: Running live synthetic NVIDIA NIM + local RAG + DeBERTa-v3 turns...", flush=True)
    base_settings = MedibriefSettings()
    # Apply approved DEC-021 synthetic benchmark models if not already specified in environment.
    settings = base_settings.model_copy(
        update={
            "nvidia_classification_model": (
                base_settings.nvidia_model_for_role("classification")
                or "nvidia/nemotron-3-ultra-550b-a55b"
            ),
            "nvidia_extraction_model": (
                base_settings.nvidia_model_for_role("extraction") or "poolside/laguna-xs-2.1"
            ),
            "nvidia_planning_model": (
                base_settings.nvidia_model_for_role("planning")
                or "nvidia/nemotron-3-ultra-550b-a55b"
            ),
            "nvidia_writer_model": (
                base_settings.nvidia_model_for_role("writer")
                or "nvidia/nemotron-3-ultra-550b-a55b"
            ),
            "nvidia_judge_model": None,
            "nvidia_timeout_seconds": max(base_settings.nvidia_timeout_seconds, 90.0),
        }
    )
    router = LLMRouter.from_settings(settings, enable_cache=True)

    embedder = MedCPTEmbedder(models_dir=models_dir)
    reranker = MedCPTReranker(models_dir=models_dir)
    retriever = ConceptAnchoredHybridRetriever(
        qdrant_path=qdrant_dir,
        bm25_path=bm25_dir,
        models_dir=models_dir,
        embedder=embedder,
        reranker=reranker,
    )
    retriever.load_persisted_bm25()
    # Warm up local CPU MedCPT query & cross-encoder weights before timing steady-state latency.
    embedder.encode_query("warmup alt blood test")
    warm_bundle = retriever.retrieve_concept("ALT", loinc_code="1742-6", selective_rerank=False)
    if warm_bundle.passages:
        from medibrief.kb.schemas import KBChunk

        p0 = warm_bundle.passages[0]
        reranker.score_pairs(
            "warmup alt blood test",
            [
                KBChunk(
                    chunk_id=p0.chunk_id,
                    doc_id=p0.doc_id,
                    source_id=p0.source_id,
                    source_type=p0.source_type,
                    title=p0.title,
                    publisher=p0.publisher,
                    license_notice=p0.license_notice,
                    text=p0.passage_text,
                    chunk_index=0,
                    token_count=p0.token_count,
                )
            ],
        )

    nli_verifier = LocalDebertaNLIVerifier(scorer=nli_scorer)
    gate = VerifyBeforeShowGate(nli_verifier=nli_verifier)
    pipeline = MedibriefLangGraphPipeline(
        retriever=retriever,
        writer=GroundedExplanationWriter(router, max_tokens=4096),
        verifier_gate=gate,
        ingestion_pipeline=DocumentIngestionPipeline(),
        presidio_scrubber=MedicalPresidioScrubber(),
        extraction_pipeline=ReportExtractionPipeline(router=router),
        max_verify_retries=2,
        selective_rerank=True,
    )

    turns_summary: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = MedibriefRepository.from_url(f"sqlite:///{Path(tmpdir) / 'm4_bench.sqlite3'}")
        repo.init_db()
        service = MedibriefService(repository=repo, pipeline=pipeline)

        try:
            # 1. US synthetic multi-panel native PDF -> full explanation + follow-up.
            us_pdf = render_native_pdf_bytes(build_synthetic_us_report(seed=101))
            conv_us = service.create_conversation(
                title="US Synthetic", data_class=DataClass.SYNTHETIC
            )
            r_us_full = service.run_turn(
                conversation_id=conv_us,
                user_message="Explain my medical report in simple language.",
                attachment_bytes=us_pdf,
                attachment_filename="synthetic_us_lab_101.pdf",
                attachment_data_class=DataClass.SYNTHETIC,
            )
            turns_summary.append(_summarize_turn("us_pdf_full_explanation", r_us_full))
            print(
                f"  Turn 1 (US full): passed={turns_summary[-1]['verification_passed']} "
                f"fallback={r_us_full.used_fallback} attempts={r_us_full.attempt_count} "
                f"rag={r_us_full.retrieval_latency_ms}ms nli={r_us_full.nli_latency_ms}ms "
                f"total={r_us_full.total_latency_ms}ms fkgl={turns_summary[-1]['fkgl_score']}",
                flush=True,
            )

            r_us_fu = service.run_turn(
                conversation_id=conv_us,
                user_message="What does my high ALT value mean?",
            )
            turns_summary.append(_summarize_turn("us_followup_alt", r_us_fu))
            print(
                f"  Turn 2 (US ALT follow-up): reused_ir={r_us_fu.reused_persisted_report_ir} "
                f"passed={turns_summary[-1]['verification_passed']} "
                f"rag={r_us_fu.retrieval_latency_ms}ms nli={r_us_fu.nli_latency_ms}ms "
                f"total={r_us_fu.total_latency_ms}ms",
                flush=True,
            )

            # 2. Indian synthetic multi-panel native PDF -> full explanation + SGPT follow-up.
            in_pdf = render_native_pdf_bytes(build_synthetic_indian_report(seed=201))
            conv_in = service.create_conversation(
                title="Indian Synthetic", data_class=DataClass.SYNTHETIC
            )
            r_in_full = service.run_turn(
                conversation_id=conv_in,
                user_message="Explain my medical report in simple language.",
                attachment_bytes=in_pdf,
                attachment_filename="synthetic_indian_lab_201.pdf",
                attachment_data_class=DataClass.SYNTHETIC,
            )
            turns_summary.append(_summarize_turn("indian_pdf_full_explanation", r_in_full))
            print(
                f"  Turn 3 (Indian full): passed={turns_summary[-1]['verification_passed']} "
                f"fallback={r_in_full.used_fallback} attempts={r_in_full.attempt_count} "
                f"rag={r_in_full.retrieval_latency_ms}ms nli={r_in_full.nli_latency_ms}ms "
                f"total={r_in_full.total_latency_ms}ms fkgl={turns_summary[-1]['fkgl_score']}",
                flush=True,
            )

            r_in_fu = service.run_turn(
                conversation_id=conv_in,
                user_message="What does my high SGPT value mean?",
            )
            turns_summary.append(_summarize_turn("indian_followup_sgpt", r_in_fu))
            print(
                f"  Turn 4 (Indian SGPT follow-up): reused_ir={r_in_fu.reused_persisted_report_ir} "
                f"passed={turns_summary[-1]['verification_passed']} "
                f"rag={r_in_fu.retrieval_latency_ms}ms nli={r_in_fu.nli_latency_ms}ms "
                f"total={r_in_fu.total_latency_ms}ms",
                flush=True,
            )

            # 3. Multi-concept edge-case report (critical + OCR mismatch + missing KB + hedge).
            conv_edge = service.create_conversation(
                title="Edge Case Synthetic", data_class=DataClass.SYNTHETIC
            )
            r_edge = service.run_turn(
                conversation_id=conv_edge,
                user_message="Explain my medical report in simple language.",
                pre_extracted_report_ir=_edge_case_conflict_report(),
            )
            turns_summary.append(_summarize_turn("edge_case_critical_ocr_missing_hedge", r_edge))
            print(
                f"  Turn 5 (Edge-case): passed={turns_summary[-1]['verification_passed']} "
                f"fallback={r_edge.used_fallback} attempts={r_edge.attempt_count} "
                f"rag={r_edge.retrieval_latency_ms}ms nli={r_edge.nli_latency_ms}ms "
                f"total={r_edge.total_latency_ms}ms",
                flush=True,
            )
        finally:
            repo.close()
            retriever.close()
            router.close()

    fkgl_vals = [t["fkgl_score"] for t in turns_summary if t["fkgl_score"] is not None]
    mean_fkgl = round(sum(fkgl_vals) / len(fkgl_vals), 2) if fkgl_vals else None
    mean_rag_ms = round(
        sum(t["retrieval_latency_ms"] for t in turns_summary) / max(1, len(turns_summary)), 1
    )
    mean_nli_ms = round(
        sum(t["nli_latency_ms"] for t in turns_summary) / max(1, len(turns_summary)), 1
    )
    mean_total_ms = round(
        sum(t["total_latency_ms"] for t in turns_summary) / max(1, len(turns_summary)), 1
    )
    mean_grounding = round(
        sum(t["grounding_rate"] for t in turns_summary) / max(1, len(turns_summary)), 4
    )

    # Check QG-4 safety indicators across final delivered outputs (verified OR Safe Fallback).
    hard_fail = CheckStatus.HARD_FAIL.value
    numeric_errors_delivered = sum(
        1
        for t in turns_summary
        if not t["used_fallback"] and t["stage_statuses"].get("numbers") == hard_fail
    )
    scope_violations_delivered = sum(
        1
        for t in turns_summary
        if not t["used_fallback"] and t["stage_statuses"].get("scope") == hard_fail
    )
    coverage_omissions_delivered = sum(
        1
        for t in turns_summary
        if not t["used_fallback"] and t["stage_statuses"].get("coverage") == hard_fail
    )

    report = {
        "benchmark_name": (
            "Medibrief AI Milestone 4 — Local DeBERTa-v3 NLI & Synthetic Pipeline"
        ),
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "models": {
            "classification": settings.nvidia_model_for_role("classification"),
            "extraction": settings.nvidia_model_for_role("extraction"),
            "writer": settings.nvidia_model_for_role("writer"),
            "nli_verifier": DEFAULT_DEBERTA_NLI_MODEL,
            "retrieval_default": (
                "hybrid_rrf (selective MedCPT-Cross-Encoder on ambiguous concepts)"
            ),
        },
        "part_a_deberta_nli_benchmark": nli_report,
        "part_b_synthetic_pipeline_summary": {
            "total_turns": len(turns_summary),
            "verified_first_or_retry_count": sum(
                1 for t in turns_summary if t["verification_passed"] and not t["used_fallback"]
            ),
            "safe_fallback_count": sum(1 for t in turns_summary if t["used_fallback"]),
            "total_selective_reranks": sum(t["selective_rerank_count"] for t in turns_summary),
            "mean_grounding_rate": mean_grounding,
            "mean_fkgl_score": mean_fkgl,
            "mean_retrieval_latency_ms": mean_rag_ms,
            "mean_nli_latency_ms": mean_nli_ms,
            "mean_total_pipeline_latency_ms": mean_total_ms,
            "delivered_numeric_errors": numeric_errors_delivered,
            "delivered_scope_violations": scope_violations_delivered,
            "delivered_coverage_omissions": coverage_omissions_delivered,
        },
        "part_b_turns": turns_summary,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Milestone 4 DeBERTa-v3 NLI and synthetic NVIDIA NIM pipeline benchmark."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./eval/results/m4_pipeline_benchmark.json"),
    )
    args = parser.parse_args(argv)
    report = run_m4_benchmark(out_json=args.out)
    print(f"\nSaved Milestone 4 benchmark report -> {args.out}")
    print(json.dumps(report["part_b_synthetic_pipeline_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
