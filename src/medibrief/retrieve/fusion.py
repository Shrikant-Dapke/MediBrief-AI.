"""Reciprocal Rank Fusion (RRF), exact LOINC candidate pooling, and token-budget capping."""

from __future__ import annotations

from dataclasses import dataclass

from medibrief.kb.schemas import KBChunk


@dataclass
class FusedCandidate:
    """Candidate chunk enriched with per-channel ranks and fused RRF score."""

    chunk: KBChunk
    bm25_rank: int | None = None
    dense_rank: int | None = None
    exact_loinc_match: bool = False
    rrf_score: float = 0.0


def reciprocal_rank_fusion(
    *,
    bm25_hits: list[tuple[KBChunk, float]],
    dense_hits: list[tuple[KBChunk, float]],
    exact_hits: list[KBChunk] | None = None,
    k: int = 60,
    exact_boost: float = 0.025,
    top_n: int = 15,
) -> list[FusedCandidate]:
    """Fuse sparse BM25, dense MedCPT, and exact LOINC/CUI metadata hits via RRF (k=60).

    RRF(d) = sum_{r in rankings} 1 / (k + rank_r(d)) + exact_boost (if exact metadata match).
    """
    pool: dict[str, FusedCandidate] = {}

    for rank, (chunk, _score) in enumerate(bm25_hits, start=1):
        cand = pool.get(chunk.chunk_id)
        if cand is None:
            cand = FusedCandidate(chunk=chunk)
            pool[chunk.chunk_id] = cand
        cand.bm25_rank = rank
        cand.rrf_score += 1.0 / (k + rank)

    for rank, (chunk, _score) in enumerate(dense_hits, start=1):
        cand = pool.get(chunk.chunk_id)
        if cand is None:
            cand = FusedCandidate(chunk=chunk)
            pool[chunk.chunk_id] = cand
        cand.dense_rank = rank
        cand.rrf_score += 1.0 / (k + rank)

    for rank, chunk in enumerate(exact_hits or [], start=1):
        cand = pool.get(chunk.chunk_id)
        if cand is None:
            cand = FusedCandidate(chunk=chunk)
            pool[chunk.chunk_id] = cand
        cand.exact_loinc_match = True
        # Give deterministic metadata matches a gentle boost so they always reach reranking.
        cand.rrf_score += exact_boost + (0.5 / (k + rank))

    ranked = sorted(
        pool.values(),
        key=lambda c: (-c.rrf_score, not c.exact_loinc_match, c.chunk.chunk_id),
    )
    for cand in ranked:
        cand.rrf_score = round(cand.rrf_score, 6)
    return ranked[:top_n]
