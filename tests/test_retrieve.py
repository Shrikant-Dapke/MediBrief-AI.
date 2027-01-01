"""Unit and integration tests for Milestone 3 local hybrid RAG, evidence auditing & privacy."""

from __future__ import annotations

import hashlib
import math
import socket
from datetime import date
from pathlib import Path

import httpx
import pytest

from eval.retrieval_bench import BENCHMARK_QUERIES_100
from medibrief.extract.schemas import (
    CertaintyStatus,
    ClinicalFinding,
    LabFlag,
    LabResult,
    ReportIR,
    ReportType,
    SafetyFlags,
)
from medibrief.kb.schemas import KBChunk, SourceType
from medibrief.privacy.data_class import DataClass
from medibrief.retrieve.bm25_store import LocalBM25Index
from medibrief.retrieve.evidence_audit import (
    audit_retrieved_evidence,
    detect_evidence_conflicts,
    evaluate_passage_staleness,
)
from medibrief.retrieve.fusion import reciprocal_rank_fusion
from medibrief.retrieve.qdrant_store import LocalQdrantStore, chunk_id_to_point_id
from medibrief.retrieve.retriever import ConceptAnchoredHybridRetriever
from medibrief.retrieve.schemas import (
    EvidencePassage,
    EvidenceStatus,
    LocalRetrievalPrivacyError,
    RetrievalMode,
)
from medibrief.terms.loinc import LoincRegistry


class _DeterministicHashEmbedder:
    """Fast local bag-of-words hashed vector embedder for deterministic unit testing."""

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


class _DeterministicLexicalReranker:
    """Deterministic pairwise reranker stub returning (logit, sigmoid_confidence)."""

    def __init__(self, force_low_confidence: bool = False) -> None:
        self._force_low = force_low_confidence

    def score_pairs(self, query: str, chunks: list[KBChunk]) -> list[tuple[float, float]]:
        if self._force_low:
            return [(-4.0, 0.018) for _ in chunks]
        q_terms = set(query.lower().replace("?", "").split())
        out: list[tuple[float, float]] = []
        for c in chunks:
            doc_terms = set(f"{c.title} {' '.join(c.aliases)} {c.text}".lower().split())
            overlap = len(q_terms & doc_terms)
            logit = -1.5 + 1.8 * overlap
            conf = 1.0 / (1.0 + math.exp(-logit))
            out.append((round(logit, 4), round(conf, 4)))
        return out


def _sample_kb_chunks() -> list[KBChunk]:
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
            license_notice="U.S. NLM MedlinePlus Public Domain",
            text=(
                "An ALT blood test measures alanine aminotransferase, an enzyme found "
                "mostly in liver cells."
            ),
            chunk_index=0,
            token_count=18,
            loinc_codes=["1742-6"],
            aliases=["ALT", "SGPT", "Alanine Aminotransferase"],
            category="lab_test",
        ),
        KBChunk(
            chunk_id="medlineplus_connect:potassium-blood-test#c0",
            doc_id="medlineplus_connect:potassium-blood-test",
            source_id="nlm-medlineplus-connect",
            source_type=SourceType.MEDLINEPLUS_CONNECT,
            title="Potassium Blood Test",
            publisher="U.S. National Library of Medicine (MedlinePlus)",
            source_url="https://medlineplus.gov/lab-tests/potassium-blood-test",
            published_or_updated_date="2026-05-15",
            license_notice="U.S. NLM MedlinePlus Public Domain",
            text=(
                "A potassium blood test checks serum potassium electrolyte levels important "
                "for heart rhythm and nerves."
            ),
            chunk_index=0,
            token_count=20,
            loinc_codes=["2823-3"],
            aliases=["Potassium", "K+"],
            category="lab_test",
        ),
        KBChunk(
            chunk_id="nci:CDR45164#c0",
            doc_id="nci:CDR45164",
            source_id="nci-cancer-terms",
            source_type=SourceType.NCI_DICTIONARY,
            title="biopsy",
            publisher="National Cancer Institute (NCI Dictionary of Cancer Terms)",
            source_url="https://www.cancer.gov/publications/dictionaries/cancer-terms/def/biopsy",
            published_or_updated_date=None,
            license_notice="U.S. NCI Public Glossary API",
            text=(
                "biopsy: The removal of cells or tissues for examination by a pathologist "
                "under a microscope."
            ),
            chunk_index=0,
            token_count=19,
            aliases=["biopsy"],
            category="nci_terminology",
        ),
        KBChunk(
            chunk_id="chv_open:hepatic-steatosis-fatty-liver#c0",
            doc_id="chv_open:hepatic-steatosis-fatty-liver",
            source_id="medibrief-chv-open",
            source_type=SourceType.CHV_LEXICON,
            title="Hepatic Steatosis (Fatty Liver)",
            publisher="Medibrief AI Open Consumer-Clinical Synonym Lexicon (CHV-Aligned)",
            source_url="https://www.nlm.nih.gov/research/umls/sourcereleasedocs/current/CHV/",
            published_or_updated_date="2026-09-01",
            license_notice="Medibrief AI open CHV-aligned educational lexicon",
            text=(
                "Hepatic steatosis is commonly known as fatty liver, meaning fat accumulation "
                "inside liver cells."
            ),
            chunk_index=0,
            token_count=18,
            umls_cuis=["C0015695"],
            aliases=["fatty liver", "hepatic steatosis", "early hepatic steatosis"],
            category="lay_synonym",
        ),
    ]


def test_source_attribution_and_all_four_retrieval_modes(tmp_path: Path) -> None:
    chunks = _sample_kb_chunks()
    qdrant = LocalQdrantStore(path=":memory:", vector_size=64)
    bm25 = LocalBM25Index(index_dir=tmp_path / "bm25")
    retriever = ConceptAnchoredHybridRetriever(
        qdrant_store=qdrant,
        bm25_index=bm25,
        embedder=_DeterministicHashEmbedder(dim=64),
        reranker=_DeterministicLexicalReranker(),
    )
    assert retriever.index_chunks(chunks) == len(chunks)
    assert qdrant.count() == len(chunks)

    # Verify bm25s persistence reload works cleanly.
    reloaded_bm25 = LocalBM25Index(index_dir=tmp_path / "bm25")
    reloaded_bm25.load()
    assert reloaded_bm25.chunk_count == len(chunks)

    # Verify deterministic Qdrant UUID5 point IDs.
    assert chunk_id_to_point_id(chunks[0].chunk_id) == chunk_id_to_point_id(chunks[0].chunk_id)

    for mode in (
        RetrievalMode.BM25,
        RetrievalMode.DENSE,
        RetrievalMode.HYBRID_RRF,
        RetrievalMode.HYBRID_RERANKED,
    ):
        bundle = retriever.retrieve_concept("What does high SGPT mean?", mode=mode, top_k=3)
        assert bundle.retrieval_mode == mode
        assert bundle.evidence_scope == "general_educational"
        assert bundle.patient_fact_override_forbidden is True
        assert len(bundle.passages) >= 1
        top = bundle.passages[0]
        assert top.doc_id == "medlineplus_connect:alt-blood-test"
        assert top.chunk_id == "medlineplus_connect:alt-blood-test#c0"
        assert top.source_id == "nlm-medlineplus-connect"
        assert top.title == "ALT Blood Test"
        assert top.publisher == "U.S. National Library of Medicine (MedlinePlus)"
        assert top.source_url == "https://medlineplus.gov/lab-tests/alt-blood-test"
        assert top.published_or_updated_date == "2026-06-01"
        assert top.passage_text == chunks[0].text
        assert top.cannot_override_report_facts is True
        assert top.evidence_scope == "general_educational"

    # Indian alias resolution check: SGPT -> 1742-6 in hybrid mode.
    hybrid_bundle = retriever.retrieve_concept(
        "What does my high SGPT value mean?",
        mode=RetrievalMode.HYBRID_RERANKED,
    )
    assert hybrid_bundle.loinc_code == "1742-6"
    assert hybrid_bundle.canonical_name == "Alanine Aminotransferase (ALT)"
    assert hybrid_bundle.passages[0].exact_loinc_match is True
    retriever.close()


def test_loinc_query_extraction_prefers_longest_phrase_and_avoids_false_positives() -> None:
    reg = LoincRegistry()
    m_a1c = reg.extract_from_query("What does my Hemoglobin A1c test mean?")
    assert m_a1c is not None and m_a1c.loinc_code == "4548-4"

    m_sgpt = reg.extract_from_query("Why is my SGPT elevated?")
    assert m_sgpt is not None and m_sgpt.loinc_code == "1742-6"

    # Non-lab medical queries must NOT falsely match a lab LOINC code.
    assert reg.extract_from_query("What is Hodgkin lymphoma?") is None
    assert reg.extract_from_query("What is a biopsy?") is None
    assert reg.extract_from_query("What does benign mean?") is None


def test_rrf_fuses_ranks_and_boosts_exact_loinc() -> None:
    chunks = _sample_kb_chunks()
    fused = reciprocal_rank_fusion(
        bm25_hits=[(chunks[1], 4.2), (chunks[0], 2.1)],
        dense_hits=[(chunks[2], 0.9), (chunks[0], 0.85)],
        exact_hits=[chunks[0]],
        k=60,
        top_n=3,
    )
    assert fused[0].chunk.chunk_id == chunks[0].chunk_id
    assert fused[0].exact_loinc_match is True
    assert fused[0].bm25_rank == 2
    assert fused[0].dense_rank == 2


def test_missing_and_low_confidence_retrieval_failures() -> None:
    chunks = _sample_kb_chunks()
    qdrant = LocalQdrantStore(path=":memory:", vector_size=64)
    bm25 = LocalBM25Index()

    # Empty query -> explicit MISSING status + warning.
    retriever = ConceptAnchoredHybridRetriever(
        qdrant_store=qdrant,
        bm25_index=bm25,
        embedder=_DeterministicHashEmbedder(dim=64),
        reranker=_DeterministicLexicalReranker(),
    )
    empty_bundle = retriever.retrieve_concept("   ")
    assert empty_bundle.status == EvidenceStatus.MISSING
    assert empty_bundle.passages == []
    assert any("No trusted local medical knowledge" in w for w in empty_bundle.warnings)

    # Empty index -> explicit MISSING status.
    missing_bundle = retriever.retrieve_concept("xylophone_nonexistent_concept")
    assert missing_bundle.status == EvidenceStatus.MISSING
    assert missing_bundle.passages == []

    # Low reranker confidence -> explicit LOW_CONFIDENCE status + caution warning.
    low_conf_retriever = ConceptAnchoredHybridRetriever(
        qdrant_store=qdrant,
        bm25_index=bm25,
        embedder=_DeterministicHashEmbedder(dim=64),
        reranker=_DeterministicLexicalReranker(force_low_confidence=True),
        min_confidence=0.25,
    )
    low_conf_retriever.index_chunks(chunks)
    low_bundle = low_conf_retriever.retrieve_concept(
        "What is biopsy?",
        mode=RetrievalMode.HYBRID_RERANKED,
    )
    assert low_bundle.status == EvidenceStatus.LOW_CONFIDENCE
    assert any("below threshold" in w for w in low_bundle.warnings)
    qdrant.close()


def test_outdated_missing_date_and_conflicting_evidence_auditing() -> None:
    ref_today = date(2026, 10, 1)

    is_stale_old, note_old = evaluate_passage_staleness("2018-01-15", reference_date=ref_today)
    assert is_stale_old is True
    assert note_old is not None and "freshness threshold" in note_old

    is_stale_none, note_none = evaluate_passage_staleness(None, reference_date=ref_today)
    assert is_stale_none is False
    assert note_none is not None and "did not provide a publication/update date" in note_none

    is_stale_fresh, note_fresh = evaluate_passage_staleness("2026-06-01", reference_date=ref_today)
    assert is_stale_fresh is False
    assert note_fresh is None

    # All-outdated bundle -> EvidenceStatus.OUTDATED
    stale_passage = EvidencePassage(
        chunk_id="old_doc#c0",
        doc_id="old_doc",
        source_id="src-a",
        source_type=SourceType.MEDLINEPLUS_TOPIC,
        title="Legacy Cholesterol Summary",
        publisher="Publisher A",
        published_or_updated_date="2017-03-01",
        license_notice="Public Domain",
        passage_text="Cholesterol is a waxy fat-like substance found in all cells.",
        token_count=15,
        confidence_score=0.92,
    )
    status_old, audited_old, conflicts_old, warnings_old = audit_retrieved_evidence(
        [stale_passage],
        reference_date=ref_today,
    )
    assert status_old == EvidenceStatus.OUTDATED
    assert audited_old[0].is_outdated is True
    assert conflicts_old == []
    assert any("freshness window" in w for w in warnings_old)

    # Conflicting numeric threshold AND contrasting urgency/safety polarity across two sources.
    p_a = EvidencePassage(
        chunk_id="doc_a#c0",
        doc_id="doc_a",
        source_id="src-a",
        source_type=SourceType.MEDLINEPLUS_CONNECT,
        title="Glucose Overview A",
        publisher="Publisher A",
        published_or_updated_date="2026-05-01",
        license_notice="Public Domain",
        passage_text=(
            "Normal range is less than 100 mg/dL for fasting blood sugar; "
            "mild shifts are generally safe with routine monitoring."
        ),
        token_count=25,
        confidence_score=0.88,
    )
    p_b = EvidencePassage(
        chunk_id="doc_b#c0",
        doc_id="doc_b",
        source_id="src-b",
        source_type=SourceType.NCI_DICTIONARY,
        title="Glucose Overview B",
        publisher="Publisher B",
        published_or_updated_date="2026-05-01",
        license_notice="Public Domain",
        passage_text=(
            "Desirable level is less than 140 mg/dL; severe abnormalities "
            "requires prompt medical evaluation as a medical emergency."
        ),
        token_count=25,
        confidence_score=0.85,
    )
    conflicts = detect_evidence_conflicts([p_a, p_b])
    conflict_types = {c.conflict_type for c in conflicts}
    assert "numeric_threshold_divergence" in conflict_types
    assert "polarity_divergence" in conflict_types

    status_c, _, audited_conflicts, warnings_c = audit_retrieved_evidence(
        [p_a, p_b],
        reference_date=ref_today,
    )
    assert status_c == EvidenceStatus.CONFLICTING
    assert len(audited_conflicts) == 2
    assert any("authoritative" in w for w in warnings_c)


def test_privacy_boundaries_and_rule_precedence_for_private_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Remote Qdrant URLs must be rejected immediately.
    for bad_url in (
        "https://cluster.cloud.qdrant.io",
        "http://10.0.0.5:6333",
        "grpc://remote-qdrant:6334",
    ):
        with pytest.raises(LocalRetrievalPrivacyError):
            LocalQdrantStore(path=bad_url)

    # 2. Private & credentialed reports must retrieve 100% locally with ZERO network calls,
    #    ZERO patient PII in concept queries, and ZERO mutation of deterministic ReportIR rules.
    qdrant = LocalQdrantStore(path=":memory:", vector_size=64)
    bm25 = LocalBM25Index()
    retriever = ConceptAnchoredHybridRetriever(
        qdrant_store=qdrant,
        bm25_index=bm25,
        embedder=_DeterministicHashEmbedder(dim=64),
        reranker=_DeterministicLexicalReranker(),
    )
    retriever.index_chunks(_sample_kb_chunks())

    # Block ALL outbound HTTP and socket connections during private retrieval.
    def _forbid_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Forbidden outbound network call attempted during local RAG!")

    monkeypatch.setattr(httpx.Client, "send", _forbid_network)
    monkeypatch.setattr(socket, "create_connection", _forbid_network)

    for private_class in (DataClass.PRIVATE_REAL, DataClass.CREDENTIALED):
        report = ReportIR(
            document_id="priv-doc-001",
            data_class=private_class,
            report_type=ReportType.LAB_REPORT,
            patient_age_years=42,
            patient_sex="M",
            lab_results=[
                LabResult(
                    test_name_raw="SGPT (ALT)",
                    test_name_normalized="Alanine Aminotransferase (ALT)",
                    loinc_code="1742-6",
                    raw_value="92",
                    numeric_value=92.0,
                    unit_raw="U/L",
                    unit_canonical="U/L",
                    ref_range_raw="10 - 40",
                    printed_flag="HIGH",
                    computed_flag=LabFlag.HIGH,
                ),
                LabResult(
                    test_name_raw="Potassium",
                    test_name_normalized="Potassium",
                    loinc_code="2823-3",
                    raw_value="6.4",
                    numeric_value=6.4,
                    unit_raw="mmol/L",
                    unit_canonical="mmol/L",
                    ref_range_raw="3.5 - 5.1",
                    printed_flag="CRITICAL_HIGH",
                    computed_flag=LabFlag.CRITICAL_HIGH,
                    is_critical=True,
                ),
            ],
            findings=[
                ClinicalFinding(
                    concept_raw="early hepatic steatosis",
                    concept_normalized="hepatic steatosis",
                    status=CertaintyStatus.POSSIBLE,
                    hedge_phrase="cannot exclude",
                )
            ],
            safety_flags=SafetyFlags(
                has_critical_values=True,
                critical_items=["Potassium: 6.4 mmol/L (CRITICAL_HIGH)"],
                has_hedged_findings=True,
            ),
            warnings=["Patient Name redacted: Rajesh Kumar MRN-998877"],
        )
        snapshot_before = report.model_dump_json()

        bundles = retriever.retrieve_for_report_ir(report, mode=RetrievalMode.HYBRID_RERANKED)

        # ReportIR deterministic rules & clinical values MUST remain byte-for-byte unchanged.
        assert report.model_dump_json() == snapshot_before
        assert "1742-6" in bundles
        assert "2823-3" in bundles
        assert "finding:early hepatic steatosis" in bundles

        for bundle in bundles.values():
            assert bundle.evidence_scope == "general_educational"
            assert bundle.patient_fact_override_forbidden is True
            # No patient PII may ever appear in queried concept strings.
            assert "Rajesh" not in bundle.concept_query
            assert "MRN-998877" not in bundle.normalized_query
            for p in bundle.passages:
                assert p.cannot_override_report_facts is True
                assert p.evidence_scope == "general_educational"

    retriever.close()


def test_benchmark_suite_has_100_balanced_queries() -> None:
    assert len(BENCHMARK_QUERIES_100) == 100
    assert len({q.query_id for q in BENCHMARK_QUERIES_100}) == 100
    categories = {q.category for q in BENCHMARK_QUERIES_100}
    assert categories == {
        "us_lab",
        "indian_alias",
        "lay_chv",
        "nci_terminology",
        "clinical_condition",
    }
    for cat in categories:
        assert sum(1 for q in BENCHMARK_QUERIES_100 if q.category == cat) == 20
    sources = {q.target_source for q in BENCHMARK_QUERIES_100}
    assert sources == {
        "medlineplus_connect",
        "medlineplus_topic",
        "nci_dictionary",
        "chv_lexicon",
    }
