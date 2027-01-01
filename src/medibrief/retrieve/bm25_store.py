"""Local sparse lexical BM25 index powered by bm25s."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bm25s

from medibrief.kb.schemas import KBChunk


def _chunk_lexical_text(chunk: KBChunk) -> str:
    parts = [chunk.title]
    if chunk.aliases:
        parts.append(" ".join(chunk.aliases))
    if chunk.loinc_codes:
        parts.append(" ".join(chunk.loinc_codes))
    parts.append(chunk.text)
    return " ".join(parts)


class LocalBM25Index:
    """Persisted local bm25s lexical retriever over KBChunks (zero remote calls)."""

    def __init__(self, index_dir: Path | None = None) -> None:
        self._index_dir = index_dir
        self._retriever: Any | None = None
        self._chunks: list[KBChunk] = []

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def build(self, chunks: list[KBChunk], *, persist: bool = True) -> None:
        """Build a local bm25s index over chunks and optionally persist to disk."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._retriever = None
            return

        corpus_texts = [_chunk_lexical_text(c) for c in self._chunks]
        corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en", show_progress=False)
        retriever = bm25s.BM25()
        retriever.index(corpus_tokens, show_progress=False)
        self._retriever = retriever

        if persist and self._index_dir is not None:
            self.save(self._index_dir)

    def save(self, index_dir: Path) -> None:
        """Persist bm25s matrix and chunk sidecar JSONL to local disk."""
        if self._retriever is None:
            return
        index_dir.mkdir(parents=True, exist_ok=True)
        self._retriever.save(str(index_dir))
        chunks_file = index_dir / "chunks.jsonl"
        with chunks_file.open("w", encoding="utf-8") as fh:
            for c in self._chunks:
                fh.write(c.model_dump_json() + "\n")

    def load(self, index_dir: Path | None = None) -> None:
        """Load a previously persisted local bm25s index from disk."""
        target = index_dir or self._index_dir
        if target is None or not (target / "chunks.jsonl").exists():
            raise FileNotFoundError(f"Local BM25 index not found at {target}")
        chunks: list[KBChunk] = []
        with (target / "chunks.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    chunks.append(KBChunk.model_validate_json(line))
        self._chunks = chunks
        self._retriever = bm25s.BM25.load(str(target), load_corpus=False)

    def search(self, query: str, *, top_k: int = 20) -> list[tuple[KBChunk, float]]:
        """Retrieve top-k lexically matching chunks with positive BM25 scores."""
        if self._retriever is None or not self._chunks or not query.strip():
            return []

        k = min(top_k, len(self._chunks))
        query_tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        indices, scores = self._retriever.retrieve(query_tokens, k=k, show_progress=False)

        hits: list[tuple[KBChunk, float]] = []
        for idx_raw, score_raw in zip(indices[0], scores[0], strict=True):
            score = float(score_raw)
            if score <= 0.0:
                continue
            idx = int(idx_raw)
            if 0 <= idx < len(self._chunks):
                hits.append((self._chunks[idx], round(score, 6)))
        return hits
