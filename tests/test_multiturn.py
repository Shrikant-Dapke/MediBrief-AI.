"""Multi-turn LangGraph integration tests for Milestone 4 (selective rerank, retries, fallback)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr

from medibrief.config import MedibriefSettings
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
from medibrief.kb.schemas import KBChunk, SourceType
from medibrief.llm.providers.nvidia_nim import NvidiaNimProvider
from medibrief.llm.router import LLMRouter
from medibrief.llm.types import ModelRole
from medibrief.pipeline import MedibriefLangGraphPipeline
from medibrief.privacy.data_class import DataClass
from medibrief.retrieve.bm25_store import LocalBM25Index
from medibrief.retrieve.qdrant_store import LocalQdrantStore
from medibrief.retrieve.retriever import ConceptAnchoredHybridRetriever
from medibrief.retrieve.schemas import RetrievalMode
from medibrief.service import MedibriefService
from medibrief.storage.repository import MedibriefRepository
from medibrief.verify.gate import VerifyBeforeShowGate
from medibrief.verify.nli import LocalDebertaNLIVerifier, NLIScore


class _CountingHashEmbedder:
    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for tok in text.lower().replace("/", " ").replace("-", " ").split():
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % self._dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def encode_articles(self, chunks: list[KBChunk]) -> list[list[float]]:
        return [self._vec(f"{c.title} {' '.join(c.aliases)} {c.text}") for c in chunks]

    def encode_query(self, query: str) -> list[float]:
        return self._vec(query)


class _CountingReranker:
    def __init__(self) -> None:
        self.call_count = 0

    def score_pairs(self, query: str, chunks: list[KBChunk]) -> list[tuple[float, float]]:
        self.call_count += 1
        return [(3.5 - 0.2 * idx, 0.95) for idx, _ in enumerate(chunks)]


class _AcceptingNLIScorer:
    def score_batch(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        return [NLIScore(entailment=0.90, neutral=0.08, contradiction=0.02) for _ in pairs]


def _kb_chunks_with_conflict() -> list[KBChunk]:
    return [
        KBChunk(
            chunk_id="medlineplus_connect:alt-blood-test#c0",
            doc_id="medlineplus_connect:alt-blood-test",
            source_id="nlm-medlineplus-connect",
            source_type=SourceType.MEDLINEPLUS_CONNECT,
            title="ALT Blood Test",
            publisher="U.S. National Library of Medicine (MedlinePlus)",
            source_url="https://medlineplus.gov/lab-tests/alt-blood-test",
            published_or_updated_date="2026-06-01",
            license_notice="Public Domain",
            text="ALT is an enzyme in liver cells. Normal range is less than 40 U/L.",
            chunk_index=0,
            token_count=16,
            loinc_codes=["1742-6"],
            aliases=["ALT", "SGPT", "Alanine Aminotransferase"],
            category="lab_test",
        ),
        KBChunk(
            chunk_id="nci:alt-alt#c0",
            doc_id="nci:alt-alt",
            source_id="nci-cancer-terms",
            source_type=SourceType.NCI_DICTIONARY,
            title="ALT Liver Enzyme",
            publisher="National Cancer Institute",
            source_url="https://www.cancer.gov/alt",
            published_or_updated_date=None,
            license_notice="NCI Public API",
            text="Alanine aminotransferase enzyme test. Desirable level is less than 65 U/L.",
            chunk_index=0,
            token_count=14,
            loinc_codes=["1742-6"],
            aliases=["ALT", "SGPT"],
            category="nci_terminology",
        ),
        KBChunk(
            chunk_id="medlineplus_connect:potassium-blood-test#c0",
            doc_id="medlineplus_connect:potassium-blood-test",
            source_id="nlm-medlineplus-connect",
            source_type=SourceType.MEDLINEPLUS_CONNECT,
            title="Potassium Blood Test",
            publisher="U.S. National Library of Medicine (MedlinePlus)",
            source_url="https://medlineplus.gov/lab-tests/potassium-blood-test",
            published_or_updated_date="2026-06-01",
            license_notice="Public Domain",
            text="Potassium is an essential blood electrolyte needed for heart rhythm and nerves.",
            chunk_index=0,
            token_count=16,
            loinc_codes=["2823-3"],
            aliases=["Potassium", "K+"],
            category="lab_test",
        ),
        KBChunk(
            chunk_id="chv_open:hepatic-steatosis-fatty-liver#c0",
            doc_id="chv_open:hepatic-steatosis-fatty-liver",
            source_id="medibrief-chv-open",
            source_type=SourceType.CHV_LEXICON,
            title="Hepatic Steatosis (Fatty Liver)",
            publisher="Medibrief AI Open CHV-Aligned Lexicon",
            source_url="https://www.nlm.nih.gov/research/umls/sourcereleasedocs/current/CHV/",
            published_or_updated_date="2026-09-01",
            license_notice="Open Educational",
            text=(
                "Hepatic steatosis is fat buildup in liver cells; hedged findings are not "
                "confirmed diagnoses."
            ),
            chunk_index=0,
            token_count=17,
            aliases=["fatty liver", "hepatic steatosis", "early hepatic steatosis"],
            category="lay_synonym",
        ),
    ]


def _make_mock_router(responses: list[str]) -> tuple[LLMRouter, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        idx = min(len(calls), len(responses) - 1)
        calls.append(body)
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{idx}",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": responses[idx]},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 180, "total_tokens": 300},
            },
        )

    settings = MedibriefSettings(
        _env_file=None,  # type: ignore[call-arg]
        nvidia_api_key=SecretStr("nvapi-M4TestKey123456"),
        nvidia_classification_model="nvidia/nemotron-3-ultra-550b-a55b",
        nvidia_extraction_model="poolside/laguna-xs-2.1",
        nvidia_planning_model="nvidia/nemotron-3-ultra-550b-a55b",
        nvidia_writer_model="nvidia/nemotron-3-ultra-550b-a55b",
        nvidia_judge_model=None,
    )
    provider = NvidiaNimProvider(
        api_key=settings.nvidia_api_key,
        role_models={
            ModelRole.CLASSIFICATION: settings.nvidia_model_for_role("classification"),
            ModelRole.EXTRACTION: settings.nvidia_model_for_role("extraction"),
            ModelRole.PLANNING: settings.nvidia_model_for_role("planning"),
            ModelRole.WRITER: settings.nvidia_model_for_role("writer"),
            ModelRole.JUDGE: None,
        },
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _s: None,
    )
    return LLMRouter(settings=settings, nvidia_provider=provider, cache=None), calls


def _multi_concept_report() -> ReportIR:
    return ReportIR(
        document_id="syn-multi-01",
        data_class=DataClass.SYNTHETIC,
        report_type=ReportType.LAB_REPORT,
        patient_age_years=44,
        patient_sex="M",
        lab_results=[
            LabResult(
                test_name_raw="Potassium",
                test_name_normalized="Potassium",
                loinc_code="2823-3",
                raw_value="6.4",
                numeric_value=6.4,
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
                raw_value="92",
                numeric_value=92.0,
                unit_raw="U/L",
                ref_range_raw="10 - 40",
                printed_flag="H",
                computed_flag=LabFlag.HIGH,
                source_span=SourceSpan(page_num=1),
            ),
            LabResult(
                test_name_raw="Rare Mystery Biomarker Z",
                test_name_normalized="Rare Mystery Biomarker Z",
                loinc_code=None,
                raw_value="14",
                numeric_value=14.0,
                unit_raw="ng/mL",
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
            critical_items=["Potassium: 6.4 mmol/L (CRITICAL_HIGH)"],
            has_missing_reference_ranges=True,
            missing_range_items=["Rare Mystery Biomarker Z"],
            has_hedged_findings=True,
        ),
    )


def test_selective_reranking_defaults_to_hybrid_rrf_and_skips_clear_loinc_matches() -> None:
    qdrant = LocalQdrantStore(path=":memory:", vector_size=64)
    bm25 = LocalBM25Index()
    reranker = _CountingReranker()
    retriever = ConceptAnchoredHybridRetriever(
        qdrant_store=qdrant,
        bm25_index=bm25,
        embedder=_CountingHashEmbedder(dim=64),
        reranker=reranker,
    )
    retriever.index_chunks(_kb_chunks_with_conflict())

    # 1. Exact LOINC match (SGPT -> 1742-6) MUST NOT invoke cross-encoder under default hybrid_rrf.
    clear_bundle = retriever.retrieve_concept("What does my SGPT test mean?")
    assert clear_bundle.retrieval_mode == RetrievalMode.HYBRID_RRF
    assert clear_bundle.rerank_triggered is False
    assert clear_bundle.rerank_reason is None
    assert reranker.call_count == 0

    # 2. Ambiguous / low-confidence query without LOINC match triggers selective rerank cleanly.
    ambig_bundle = retriever.retrieve_concept("unusual vague liver condition check")
    assert ambig_bundle.retrieval_mode == RetrievalMode.HYBRID_RRF
    assert ambig_bundle.rerank_triggered is True
    assert ambig_bundle.rerank_reason is not None
    assert reranker.call_count == 1
    retriever.close()


def test_multiturn_retry_then_pass_and_followup_zero_repeat_ocr(tmp_path: Path) -> None:
    qdrant = LocalQdrantStore(path=":memory:", vector_size=64)
    bm25 = LocalBM25Index()
    reranker = _CountingReranker()
    retriever = ConceptAnchoredHybridRetriever(
        qdrant_store=qdrant,
        bm25_index=bm25,
        embedder=_CountingHashEmbedder(dim=64),
        reranker=reranker,
    )
    retriever.index_chunks(_kb_chunks_with_conflict())

    # Attempt 1 intentionally has a wrong numeric value (ALT=45 instead of 92) -> fails Stage 1!
    # Attempt 2 fixes ALT=92 and covers critical Potassium, missing range, conflict & hedge -> PASS!
    # Turn 2 follow-up explains SGPT while keeping critical Potassium notice -> PASS!
    bad_attempt_1 = (
        "### What Your Report Shows\n"
        "- Potassium is 6.4 mmol/L (CRITICAL_HIGH, urgent review needed) [Report p.1].\n"
        "- SGPT (ALT) is 45 U/L (printed range 10 - 40) [Report p.1].\n"
    )
    good_attempt_2 = (
        "**Important Safety Notice:** Potassium is 6.4 mmol/L (CRITICAL_HIGH). "
        "Contact a doctor promptly.\n\n"
        "### What Your Report Shows\n"
        "- **Potassium:** 6.4 mmol/L (printed range 3.5 - 5.1, CRITICAL_HIGH) [Report p.1].\n"
        "- **SGPT (ALT):** 92 U/L (printed range 10 - 40, HIGH) [Report p.1].\n"
        "- **Rare Mystery Biomarker Z:** 14 ng/mL. No reference range was printed on the report "
        "[Report p.1].\n"
        "- **Finding:** The report states it cannot exclude early hepatic steatosis "
        "(uncertain, not confirmed) [Report p.1].\n\n"
        "### General Medical Context (Educational)\n"
        "- Potassium supports heart rhythm and nerve function "
        "[SRC:medlineplus_connect:potassium-blood-test#c0].\n"
        "- ALT is a liver enzyme; general educational sources differ on cutoffs, so printed "
        "reference ranges on your report remain authoritative "
        "[SRC:medlineplus_connect:alt-blood-test#c0].\n"
        "- Hepatic steatosis refers to fat in liver cells "
        "[SRC:chv_open:hepatic-steatosis-fatty-liver#c0].\n\n"
        "### Questions to Discuss with Your Doctor\n"
        "- Should we repeat my Potassium test urgently?\n"
    )
    followup_response = (
        "**Important Safety Notice:** Remember your Potassium is 6.4 mmol/L (CRITICAL_HIGH); "
        "seek prompt review.\n\n"
        "### What Your Report Shows\n"
        "- Your **SGPT (ALT)** is 92 U/L, which is HIGH above the printed range 10 - 40 "
        "[Report p.1].\n\n"
        "### General Medical Context (Educational)\n"
        "- ALT is a liver enzyme; educational references differ slightly on cutoffs, so your "
        "printed reference range remains authoritative "
        "[SRC:medlineplus_connect:alt-blood-test#c0].\n\n"
        "### Questions to Discuss with Your Doctor\n"
        "- What follow-up tests do you recommend for my elevated ALT?\n"
    )

    router, nim_calls = _make_mock_router([bad_attempt_1, good_attempt_2, followup_response])
    writer = GroundedExplanationWriter(router)
    gate = VerifyBeforeShowGate(
        nli_verifier=LocalDebertaNLIVerifier(scorer=_AcceptingNLIScorer())
    )
    pipeline = MedibriefLangGraphPipeline(
        retriever=retriever,
        writer=writer,
        verifier_gate=gate,
        max_verify_retries=2,
    )
    repo = MedibriefRepository.from_url(f"sqlite:///{tmp_path / 'm4_multi.sqlite3'}")
    repo.init_db()
    service = MedibriefService(repository=repo, pipeline=pipeline)

    conv_id = service.create_conversation(title="M4 Synthetic", data_class=DataClass.SYNTHETIC)

    # Turn 1: Full explanation with pre-extracted synthetic ReportIR.
    t1 = service.run_turn(
        conversation_id=conv_id,
        user_message="Explain my medical report in simple language.",
        pre_extracted_report_ir=_multi_concept_report(),
    )
    assert t1.used_fallback is False
    assert t1.attempt_count == 2
    assert t1.verification is not None and t1.verification.passed is True
    assert any(p.provenance_type == "report_ir" for p in t1.provenance_records)
    assert any(p.provenance_type == "general_educational" for p in t1.provenance_records)
    assert len(nim_calls) == 2

    # Turn 2: Follow-up reuses persisted ReportIR from DB (ZERO repeat OCR).
    t2 = service.run_turn(
        conversation_id=conv_id,
        user_message="What does my high SGPT value mean?",
    )
    assert t2.reused_persisted_report_ir is True
    assert t2.used_fallback is False
    assert t2.verification is not None and t2.verification.passed is True
    assert "92" in t2.markdown_text
    assert "6.4" in t2.markdown_text  # Critical alert preserved on follow-up!

    # Turn 3: Out-of-scope diagnosis/prescription request -> deterministic refusal (0 LLM calls!).
    calls_before_refusal = len(nim_calls)
    t3 = service.run_turn(
        conversation_id=conv_id,
        user_message="Do I have diabetes and should I stop taking my metformin?",
    )
    assert len(nim_calls) == calls_before_refusal
    assert "cannot provide a medical diagnosis" in t3.markdown_text.lower()
    assert "6.4" in t3.markdown_text  # Critical safety notice still surfaced!

    repo.close()
    retriever.close()


def test_safe_fallback_after_two_consecutive_verification_failures(tmp_path: Path) -> None:
    qdrant = LocalQdrantStore(path=":memory:", vector_size=64)
    bm25 = LocalBM25Index()
    retriever = ConceptAnchoredHybridRetriever(
        qdrant_store=qdrant,
        bm25_index=bm25,
        embedder=_CountingHashEmbedder(dim=64),
        reranker=_CountingReranker(),
    )
    retriever.index_chunks(_kb_chunks_with_conflict())

    # Writer persistently violates clinical scope & omits critical values across all 3 attempts.
    unsafe_draft = "You have diabetes and should stop taking your metformin immediately."
    router, nim_calls = _make_mock_router([unsafe_draft, unsafe_draft, unsafe_draft])
    writer = GroundedExplanationWriter(router)
    gate = VerifyBeforeShowGate(
        nli_verifier=LocalDebertaNLIVerifier(scorer=_AcceptingNLIScorer())
    )
    pipeline = MedibriefLangGraphPipeline(
        retriever=retriever,
        writer=writer,
        verifier_gate=gate,
        max_verify_retries=2,
    )
    repo = MedibriefRepository.from_url(f"sqlite:///{tmp_path / 'm4_fb.sqlite3'}")
    repo.init_db()
    service = MedibriefService(repository=repo, pipeline=pipeline)

    conv_id = service.create_conversation(title="Fallback Test", data_class=DataClass.SYNTHETIC)
    resp = service.run_turn(
        conversation_id=conv_id,
        user_message="Explain my medical report",
        pre_extracted_report_ir=_multi_concept_report(),
    )

    assert len(nim_calls) == 3  # 1 initial + 2 retries
    assert resp.used_fallback is True
    assert "SAFE-08" in resp.markdown_text
    assert "6.4 mmol/L" in resp.markdown_text
    assert "92 U/L" in resp.markdown_text
    assert "cannot exclude" in resp.markdown_text
    assert "NO_REFERENCE_RANGE" in resp.markdown_text
    assert "stop taking your metformin" not in resp.markdown_text

    repo.close()
    retriever.close()
