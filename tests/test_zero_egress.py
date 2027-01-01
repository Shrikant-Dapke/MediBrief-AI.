"""Zero-network-egress privacy tests for PRIVATE_REAL and CREDENTIALED reports (Milestone 4).

Proves that across the complete Milestone 4 pipeline (ingestion, Presidio PII scrubbing,
local concept-anchored hybrid RAG, local verification, Safe Fallback, and SQL persistence),
PRIVATE_REAL and CREDENTIALED data execute ZERO outbound HTTP or socket calls to NVIDIA NIM
or any external service.
"""

from __future__ import annotations

import hashlib
import math
import socket
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from eval.synthetic_gen import build_synthetic_us_report, render_native_pdf_bytes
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
from medibrief.ingest.pipeline import DocumentIngestionPipeline
from medibrief.kb.schemas import KBChunk, SourceType
from medibrief.llm.providers.nvidia_nim import NvidiaNimProvider
from medibrief.llm.router import LLMRouter
from medibrief.llm.types import ModelRole
from medibrief.pipeline import MedibriefLangGraphPipeline
from medibrief.privacy.data_class import DataClass
from medibrief.privacy.presidio_filter import MedicalPresidioScrubber
from medibrief.retrieve.bm25_store import LocalBM25Index
from medibrief.retrieve.qdrant_store import LocalQdrantStore
from medibrief.retrieve.retriever import ConceptAnchoredHybridRetriever
from medibrief.service import MedibriefService
from medibrief.storage.repository import MedibriefRepository
from medibrief.verify.gate import VerifyBeforeShowGate
from medibrief.verify.nli import LocalDebertaNLIVerifier, NLIScore


class _LocalOnlyEmbedder:
    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * 32
        for tok in text.lower().split():
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % 32] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def encode_articles(self, chunks: list[KBChunk]) -> list[list[float]]:
        return [self._vec(f"{c.title} {c.text}") for c in chunks]

    def encode_query(self, query: str) -> list[float]:
        return self._vec(query)


class _LocalOnlyReranker:
    def score_pairs(self, _query: str, chunks: list[KBChunk]) -> list[tuple[float, float]]:
        return [(2.0, 0.88) for _ in chunks]


class _LocalOnlyNLIScorer:
    def score_batch(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        return [NLIScore(entailment=0.90, neutral=0.08, contradiction=0.02) for _ in pairs]


@pytest.mark.parametrize("blocked_class", [DataClass.PRIVATE_REAL, DataClass.CREDENTIALED])
def test_zero_network_egress_across_full_pipeline_for_private_and_credentialed_data(
    blocked_class: DataClass,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network_calls = 0

    def _forbid_network(*_args: object, **_kwargs: object) -> None:
        nonlocal network_calls
        network_calls += 1
        raise AssertionError(
            f"PRIVACY VIOLATION: Outbound network call attempted for {blocked_class.value}!"
        )

    monkeypatch.setattr(httpx.Client, "send", _forbid_network)
    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    settings = MedibriefSettings(
        _env_file=None,  # type: ignore[call-arg]
        nvidia_api_key=SecretStr("nvapi-ShouldNeverBeCalled123"),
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
    )
    router = LLMRouter(settings=settings, nvidia_provider=provider, cache=None)

    qdrant = LocalQdrantStore(path=":memory:", vector_size=32)
    bm25 = LocalBM25Index()
    retriever = ConceptAnchoredHybridRetriever(
        qdrant_store=qdrant,
        bm25_index=bm25,
        embedder=_LocalOnlyEmbedder(),
        reranker=_LocalOnlyReranker(),
    )
    retriever.index_chunks(
        [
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
                text="Potassium is an electrolyte important for heart rhythm and muscle function.",
                chunk_index=0,
                token_count=14,
                loinc_codes=["2823-3"],
                aliases=["Potassium", "K+"],
            )
        ]
    )

    pipeline = MedibriefLangGraphPipeline(
        retriever=retriever,
        writer=GroundedExplanationWriter(router),
        verifier_gate=VerifyBeforeShowGate(
            nli_verifier=LocalDebertaNLIVerifier(scorer=_LocalOnlyNLIScorer())
        ),
        ingestion_pipeline=DocumentIngestionPipeline(),
        presidio_scrubber=MedicalPresidioScrubber(),
    )
    db_path = tmp_path / f"egress_{blocked_class.value}.db"
    repo = MedibriefRepository.from_url(f"sqlite:///{db_path}")
    repo.init_db()
    service = MedibriefService(repository=repo, pipeline=pipeline)

    # Scenario A: Raw PDF upload classified as PRIVATE_REAL / CREDENTIALED -> 0 network calls.
    pdf_bytes = render_native_pdf_bytes(build_synthetic_us_report(seed=101))
    conv_a = service.create_conversation(title="Private PDF", data_class=DataClass.SYNTHETIC)
    resp_a = service.run_turn(
        conversation_id=conv_a,
        user_message="Explain my medical report.",
        attachment_bytes=pdf_bytes,
        attachment_filename="private_patient_lab.pdf",
        attachment_data_class=blocked_class,
    )
    assert network_calls == 0
    assert resp_a.privacy_blocked is True
    assert resp_a.effective_data_class == blocked_class
    assert "Privacy Protection Notice" in resp_a.markdown_text

    # Scenario B: Pre-extracted private ReportIR -> local RAG + Safe Fallback, 0 calls.
    priv_ir = ReportIR(
        document_id="priv-ir-01",
        data_class=blocked_class,
        report_type=ReportType.LAB_REPORT,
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
            )
        ],
        findings=[
            ClinicalFinding(
                concept_raw="early hepatic steatosis",
                status=CertaintyStatus.POSSIBLE,
                hedge_phrase="cannot exclude",
                source_span=SourceSpan(page_num=1),
            )
        ],
        safety_flags=SafetyFlags(
            has_critical_values=True,
            critical_items=["Potassium: 6.4 mmol/L (CRITICAL_HIGH)"],
            has_hedged_findings=True,
        ),
    )
    conv_b = service.create_conversation(title="Private IR", data_class=DataClass.SYNTHETIC)
    resp_b = service.run_turn(
        conversation_id=conv_b,
        user_message="Explain my potassium result.",
        pre_extracted_report_ir=priv_ir,
    )
    assert network_calls == 0
    assert resp_b.privacy_blocked is True
    assert resp_b.used_fallback is True
    assert resp_b.effective_data_class == blocked_class
    assert "6.4 mmol/L" in resp_b.markdown_text
    assert "Privacy Protection Notice" in resp_b.markdown_text

    # Scenario C: Follow-up on tainted conversation STILL executes 0 network calls!
    resp_c = service.run_turn(
        conversation_id=conv_b,
        user_message="What does my potassium mean?",
    )
    assert network_calls == 0
    assert resp_c.reused_persisted_report_ir is True
    assert resp_c.privacy_blocked is True
    assert resp_c.effective_data_class == blocked_class

    repo.close()
    retriever.close()
    router.close()
