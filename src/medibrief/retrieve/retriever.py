"""Concept-anchored local hybrid RAG retriever (Exact LOINC + bm25s + MedCPT + RRF + Reranker).

Implements SYSTEM_ARCHITECTURE.md §5 and DEC-009:
- Runs 100% locally on CPU (Qdrant Local + bm25s + MedCPT-Query-Encoder + MedCPT-Cross-Encoder).
- Never sends private patient data or ReportIR text to external embedding or retrieval APIs.
- Never mutates or overrides deterministic clinical rules or verified ReportIR values.
- Clearly marks all retrieved evidence as `evidence_scope="general_educational"`.
- Handles outdated, conflicting, missing, and low-confidence evidence explicitly.
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Protocol

from medibrief.extract.schemas import ReportIR
from medibrief.kb.schemas import KBChunk
from medibrief.retrieve.bm25_store import LocalBM25Index
from medibrief.retrieve.embeddings import MedCPTEmbedder
from medibrief.retrieve.evidence_audit import (
    DEFAULT_MAX_EVIDENCE_AGE_YEARS,
    DEFAULT_MIN_CONFIDENCE,
    audit_retrieved_evidence,
)
from medibrief.retrieve.fusion import FusedCandidate, reciprocal_rank_fusion
from medibrief.retrieve.qdrant_store import LocalQdrantStore
from medibrief.retrieve.reranker import MedCPTReranker
from medibrief.retrieve.schemas import (
    ConceptGroundingBundle,
    EvidencePassage,
    RetrievalMode,
)
from medibrief.terms.loinc import LoincRegistry


class EmbedderProtocol(Protocol):
    def encode_articles(self, chunks: list[KBChunk]) -> list[list[float]]: ...
    def encode_query(self, query: str) -> list[float]: ...


class RerankerProtocol(Protocol):
    def score_pairs(self, query: str, chunks: list[KBChunk]) -> list[tuple[float, float]]: ...


class ConceptAnchoredHybridRetriever:
    """Local hybrid biomedical retriever anchored per clinical concept (LOINC/name/finding)."""

    def __init__(
        self,
        *,
        qdrant_store: LocalQdrantStore | None = None,
        bm25_index: LocalBM25Index | None = None,
        embedder: EmbedderProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        loinc_registry: LoincRegistry | None = None,
        qdrant_path: Path | str | None = Path("./data/qdrant"),
        bm25_path: Path | None = Path("./data/bm25"),
        models_dir: Path | None = Path("./data/models"),
        rrf_k: int = 60,
        max_age_years: int = DEFAULT_MAX_EVIDENCE_AGE_YEARS,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    ) -> None:
        self._qdrant = qdrant_store or LocalQdrantStore(path=qdrant_path)
        self._bm25 = bm25_index or LocalBM25Index(index_dir=bm25_path)
        self._embedder: EmbedderProtocol = embedder or MedCPTEmbedder(models_dir=models_dir)
        self._reranker: RerankerProtocol = reranker or MedCPTReranker(models_dir=models_dir)
        self._loinc = loinc_registry or LoincRegistry()
        self._rrf_k = rrf_k
        self._max_age_years = max_age_years
        self._min_confidence = min_confidence

    def index_chunks(self, chunks: list[KBChunk], *, recreate: bool = True) -> int:
        """Index KBChunks into both local bm25s and local Qdrant using MedCPT-Article-Encoder."""
        self._bm25.build(chunks, persist=True)
        vectors = self._embedder.encode_articles(chunks)
        return self._qdrant.upsert_chunks(chunks, vectors, recreate=recreate)

    def load_persisted_bm25(self) -> None:
        """Load an already-built local bm25s index from disk."""
        self._bm25.load()

    def retrieve_concept(
        self,
        query: str,
        *,
        loinc_code: str | None = None,
        umls_cui: str | None = None,
        mode: RetrievalMode = RetrievalMode.HYBRID_RRF,
        selective_rerank: bool = True,
        top_k: int = 3,
        candidate_k: int = 20,
        rrf_top_n: int = 10,
        max_tokens: int = 500,
        reference_date: date | None = None,
    ) -> ConceptGroundingBundle:
        """Retrieve cited, audited general educational evidence for a single medical concept.

        Uses `hybrid_rrf` as the default retrieval path and triggers local CPU
        `MedCPT-Cross-Encoder` reranking selectively only for ambiguous or low-confidence
        concepts (unless `mode=RetrievalMode.HYBRID_RERANKED` forces reranking).
        """
        t0 = time.perf_counter()
        cleaned_query = " ".join(query.strip().split())

        # Query normalization: resolve US/Indian lab aliases (e.g., SGPT -> ALT + 1742-6)
        # for concept-anchored hybrid modes; keep raw query for unassisted single-mode baselines.
        resolved_loinc = loinc_code
        canonical_name: str | None = None
        use_concept_expansion = mode in {RetrievalMode.HYBRID_RRF, RetrievalMode.HYBRID_RERANKED}
        if use_concept_expansion:
            loinc_match = self._loinc.extract_from_query(cleaned_query)
            if loinc_match is not None:
                resolved_loinc = resolved_loinc or loinc_match.loinc_code
                canonical_name = loinc_match.canonical_name
            elif resolved_loinc:
                entry = self._loinc.lookup_by_loinc(resolved_loinc)
                if entry is not None:
                    canonical_name = entry.canonical_name

        norm_parts = [cleaned_query]
        if use_concept_expansion:
            if canonical_name and canonical_name.lower() not in cleaned_query.lower():
                norm_parts.append(canonical_name)
            if resolved_loinc and resolved_loinc not in cleaned_query:
                norm_parts.append(resolved_loinc)
        normalized_query = " ".join(norm_parts).strip()

        if not cleaned_query and not resolved_loinc and not umls_cui:
            status, passages, conflicts, warnings = audit_retrieved_evidence(
                [],
                reference_date=reference_date,
                max_age_years=self._max_age_years,
                min_confidence=self._min_confidence,
            )
            return ConceptGroundingBundle(
                concept_query=query,
                normalized_query="",
                loinc_code=resolved_loinc,
                canonical_name=canonical_name,
                status=status,
                passages=passages,
                conflicts=conflicts,
                warnings=warnings,
                total_tokens=0,
                retrieval_mode=mode,
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        bm25_hits = (
            self._bm25.search(normalized_query, top_k=candidate_k)
            if mode in {RetrievalMode.BM25, RetrievalMode.HYBRID_RRF, RetrievalMode.HYBRID_RERANKED}
            else []
        )
        dense_modes = {RetrievalMode.DENSE, RetrievalMode.HYBRID_RRF, RetrievalMode.HYBRID_RERANKED}
        dense_hits = (
            self._qdrant.dense_search(
                self._embedder.encode_query(normalized_query),
                top_k=candidate_k,
            )
            if mode in dense_modes
            else []
        )
        exact_hits = (
            self._qdrant.lookup_by_metadata(
                loinc_code=resolved_loinc,
                umls_cui=umls_cui,
                limit=8,
            )
            if mode in {RetrievalMode.HYBRID_RRF, RetrievalMode.HYBRID_RERANKED}
            and (resolved_loinc or umls_cui)
            else []
        )

        # Build candidate list according to requested retrieval mode.
        candidates: list[FusedCandidate]
        if mode is RetrievalMode.BM25:
            candidates = [
                FusedCandidate(chunk=c, bm25_rank=r, rrf_score=round(s, 6))
                for r, (c, s) in enumerate(bm25_hits[:rrf_top_n], start=1)
            ]
        elif mode is RetrievalMode.DENSE:
            candidates = [
                FusedCandidate(chunk=c, dense_rank=r, rrf_score=round(s, 6))
                for r, (c, s) in enumerate(dense_hits[:rrf_top_n], start=1)
            ]
        else:
            candidates = reciprocal_rank_fusion(
                bm25_hits=bm25_hits,
                dense_hits=dense_hits,
                exact_hits=exact_hits,
                k=self._rrf_k,
                top_n=rrf_top_n,
            )

        # Decide whether to run local CPU MedCPT-Cross-Encoder reranking:
        # - Always in explicit HYBRID_RERANKED mode.
        # - Selectively in default HYBRID_RRF mode only when ambiguous or low-confidence.
        # - Never in pure single-mode baselines (BM25 / DENSE) or when selective_rerank=False.
        rerank_triggered = False
        rerank_reason: str | None = None
        if candidates:
            if mode is RetrievalMode.HYBRID_RERANKED:
                rerank_triggered = True
                rerank_reason = "forced_hybrid_reranked_mode"
            elif mode is RetrievalMode.HYBRID_RRF and selective_rerank:
                rerank_reason = self._check_selective_rerank_trigger(
                    candidates,
                    dense_hits=dense_hits,
                )
                rerank_triggered = rerank_reason is not None

        scored_passages: list[EvidencePassage] = []
        if candidates:
            if rerank_triggered:
                rerank_query = (
                    f"{cleaned_query} ({canonical_name})"
                    if canonical_name and canonical_name.lower() not in cleaned_query.lower()
                    else cleaned_query
                )
                rerank_scores = self._reranker.score_pairs(
                    rerank_query,
                    [c.chunk for c in candidates],
                )
                ranked_pairs = list(zip(candidates, rerank_scores, strict=True))
                ce_logits = [pair[1][0] for pair in ranked_pairs]
                rrf_vals = [pair[0].rrf_score for pair in ranked_pairs]
                min_ce, max_ce = min(ce_logits), max(ce_logits)
                min_rrf, max_rrf = min(rrf_vals), max(rrf_vals)
                ce_span = max_ce - min_ce
                rrf_span = max_rrf - min_rrf

                def _blended_rank_key(
                    item: tuple[FusedCandidate, tuple[float, float]],
                ) -> tuple[float, float, float]:
                    cand, (logit, _conf) = item
                    norm_ce = (logit - min_ce) / ce_span if ce_span > 1e-9 else 1.0
                    norm_rrf = (cand.rrf_score - min_rrf) / rrf_span if rrf_span > 1e-9 else 1.0
                    loinc_bonus = 0.08 if cand.exact_loinc_match else 0.0
                    blended = (0.45 * norm_ce) + (0.55 * norm_rrf) + loinc_bonus
                    return (-blended, -logit, -cand.rrf_score)

                # Fuse MedCPT cross-encoder semantic discrimination with multi-channel RRF
                # consensus so length-bias logit jitter cannot override unanimous BM25+Dense hits.
                ranked_pairs.sort(key=_blended_rank_key)
                for cand, (logit, conf) in ranked_pairs:
                    scored_passages.append(
                        self._to_passage(cand, rerank_logit=logit, confidence=conf)
                    )
            else:
                # Calibrate heuristic confidence for fast RRF and single-mode paths.
                max_score = max((c.rrf_score for c in candidates), default=1.0) or 1.0
                for cand in candidates:
                    if mode is RetrievalMode.DENSE:
                        conf = min(max(cand.rrf_score, 0.0), 1.0)
                    else:
                        conf = min(max(cand.rrf_score / max_score, 0.0), 1.0)
                    scored_passages.append(
                        self._to_passage(cand, rerank_logit=None, confidence=round(conf, 4))
                    )

        # Enforce top_k and per-concept token budget (300-500 tokens, always keep top-1 if present).
        selected: list[EvidencePassage] = []
        used_tokens = 0
        seen_chunk_ids: set[str] = set()
        for passage in scored_passages:
            if len(selected) >= top_k:
                break
            if passage.chunk_id in seen_chunk_ids:
                continue
            if selected and (used_tokens + passage.token_count) > max_tokens:
                continue
            seen_chunk_ids.add(passage.chunk_id)
            selected.append(passage)
            used_tokens += passage.token_count

        status, audited_passages, conflicts, warnings = audit_retrieved_evidence(
            selected,
            reference_date=reference_date,
            max_age_years=self._max_age_years,
            min_confidence=self._min_confidence,
        )

        return ConceptGroundingBundle(
            concept_query=query,
            normalized_query=normalized_query,
            loinc_code=resolved_loinc,
            canonical_name=canonical_name,
            status=status,
            passages=audited_passages,
            conflicts=conflicts,
            warnings=warnings,
            total_tokens=sum(p.token_count for p in audited_passages),
            retrieval_mode=mode,
            rerank_triggered=rerank_triggered,
            rerank_reason=rerank_reason,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    @staticmethod
    def _check_selective_rerank_trigger(
        candidates: list[FusedCandidate],
        *,
        dense_hits: list[tuple[KBChunk, float]],
    ) -> str | None:
        """Return an explicit trigger reason only when RRF top candidates are ambiguous/weak."""
        if not candidates:
            return None
        top = candidates[0]
        # Deterministic exact LOINC/CUI anchor or unanimous BM25+Dense #1 needs no reranking.
        if top.exact_loinc_match:
            return None
        if top.bm25_rank == 1 and top.dense_rank == 1:
            return None

        # 1. Single-channel hit (no cross-modal BM25 + Dense agreement on top candidate).
        if top.bm25_rank is None or top.dense_rank is None:
            return "single_channel_candidate"

        # 2. Low semantic cosine similarity on the top dense candidate.
        dense_score_by_id = {c.chunk_id: s for c, s in dense_hits}
        top_dense_sim = dense_score_by_id.get(top.chunk.chunk_id)
        if top_dense_sim is not None and top_dense_sim < 0.72:
            return "low_dense_confidence"

        # 3. Tight RRF margin between two distinct documents (rank ambiguity).
        second_diff_doc = next(
            (c for c in candidates[1:] if c.chunk.doc_id != top.chunk.doc_id),
            None,
        )
        if second_diff_doc is not None and top.rrf_score > 0:
            rel_gap = (top.rrf_score - second_diff_doc.rrf_score) / top.rrf_score
            if rel_gap < 0.08:
                return "ambiguous_top_margin"

        return None

    def retrieve_for_report_ir(
        self,
        report: ReportIR,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID_RRF,
        selective_rerank: bool = True,
        top_k: int = 3,
        max_tokens_per_concept: int = 500,
    ) -> dict[str, ConceptGroundingBundle]:
        """Retrieve local educational context per concept in a ReportIR without mutating it.

        Privacy & Rule Precedence Invariants:
        - Executes 100% locally (even for PRIVATE_REAL / CREDENTIALED reports) using ONLY
          non-identifying medical concept names & LOINC codes (zero patient PII queried).
        - Uses `hybrid_rrf` by default with selective cross-encoder reranking only for
          ambiguous/low-confidence concepts.
        - Never mutates `report` or overrides deterministic clinical flags/reference ranges.
        """
        bundles: dict[str, ConceptGroundingBundle] = {}

        for lab in report.lab_results:
            concept_key = lab.loinc_code or lab.test_name_normalized or lab.test_name_raw
            if concept_key in bundles:
                continue
            query = lab.test_name_normalized or lab.test_name_raw
            bundles[concept_key] = self.retrieve_concept(
                query,
                loinc_code=lab.loinc_code,
                mode=mode,
                selective_rerank=selective_rerank,
                top_k=top_k,
                max_tokens=max_tokens_per_concept,
            )

        for finding in report.findings:
            concept_key = f"finding:{finding.concept_raw.lower()}"
            if concept_key in bundles:
                continue
            bundles[concept_key] = self.retrieve_concept(
                finding.concept_normalized or finding.concept_raw,
                mode=mode,
                selective_rerank=selective_rerank,
                top_k=top_k,
                max_tokens=max_tokens_per_concept,
            )

        return bundles

    @staticmethod
    def _to_passage(
        cand: FusedCandidate,
        *,
        rerank_logit: float | None,
        confidence: float,
    ) -> EvidencePassage:
        c = cand.chunk
        return EvidencePassage(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            source_id=c.source_id,
            source_type=c.source_type,
            title=c.title,
            publisher=c.publisher,
            source_url=c.source_url,
            published_or_updated_date=c.published_or_updated_date,
            license_notice=c.license_notice,
            passage_text=c.text,
            token_count=c.token_count,
            loinc_codes=list(c.loinc_codes),
            bm25_rank=cand.bm25_rank,
            dense_rank=cand.dense_rank,
            exact_loinc_match=cand.exact_loinc_match,
            rrf_score=cand.rrf_score,
            rerank_logit=rerank_logit,
            confidence_score=confidence,
        )

    def close(self) -> None:
        self._qdrant.close()
