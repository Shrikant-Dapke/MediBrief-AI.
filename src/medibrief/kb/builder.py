"""Reproducible local trusted medical KB builder (MedlinePlus + NCI + CHV -> JSONL + manifest).

Writes all downloaded and chunked artifacts strictly into local .gitignored storage
(`./data/kb/`), never committing raw third-party licensed pages or UMLS files into Git.

Run via:
    uv run python -m medibrief.kb.builder --out ./data/kb
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from medibrief.kb.chunker import chunk_kb_document
from medibrief.kb.chv import (
    OPEN_CHV_LICENSE,
    UMLS_CHV_LICENSE,
    build_open_chv_aligned_documents,
    load_official_chv_flatfile,
)
from medibrief.kb.medlineplus import (
    MEDLINEPLUS_LICENSE,
    fetch_medlineplus_connect_for_catalog,
    fetch_medlineplus_topics_xml,
)
from medibrief.kb.nci import NCI_LICENSE, fetch_nci_glossary_terms
from medibrief.kb.schemas import KBChunk, KBDocument, KBManifest
from medibrief.terms.loinc import LoincRegistry


def build_local_kb(
    output_dir: Path,
    *,
    include_medlineplus_connect: bool = True,
    include_medlineplus_topics: bool = True,
    include_nci: bool = True,
    include_open_chv: bool = True,
    local_medlineplus_xml: Path | None = None,
    local_nci_json: Path | None = None,
    local_chv_tsv: Path | None = None,
    max_medlineplus_topics: int = 120,
    max_chunk_tokens: int = 340,
) -> tuple[list[KBDocument], list[KBChunk], KBManifest]:
    """Ingest MedlinePlus, NCI, and CHV sources locally, chunk deterministically, and persist."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_dir = output_dir / "raw_cache"
    raw_cache_dir.mkdir(parents=True, exist_ok=True)

    loinc_reg = LoincRegistry()
    documents: list[KBDocument] = []
    seen_ids: set[str] = set()

    def _add_docs(batch: list[KBDocument]) -> None:
        for d in batch:
            if d.doc_id not in seen_ids:
                seen_ids.add(d.doc_id)
                documents.append(d)

    if include_medlineplus_connect:
        _add_docs(fetch_medlineplus_connect_for_catalog(loinc_registry=loinc_reg))

    if include_medlineplus_topics:
        _add_docs(
            fetch_medlineplus_topics_xml(
                local_xml_or_zip=local_medlineplus_xml,
                cache_zip_path=raw_cache_dir / "mplus_topics_latest.zip",
                max_topics=max_medlineplus_topics,
            )
        )

    if include_nci:
        _add_docs(fetch_nci_glossary_terms(local_json_path=local_nci_json))

    if local_chv_tsv is not None and local_chv_tsv.exists():
        _add_docs(load_official_chv_flatfile(local_chv_tsv))
    elif include_open_chv:
        _add_docs(build_open_chv_aligned_documents())

    chunks: list[KBChunk] = []
    for doc in documents:
        chunks.extend(chunk_kb_document(doc, max_tokens=max_chunk_tokens))

    doc_counts = Counter(d.source_type.value for d in documents)
    chunk_counts = Counter(c.source_type.value for c in chunks)

    licenses = [
        {
            "source": "MedlinePlus (Connect + Health Topics XML)",
            "publisher": "U.S. National Library of Medicine",
            "terms": MEDLINEPLUS_LICENSE,
        },
        {
            "source": "NCI Dictionary of Cancer Terms",
            "publisher": "U.S. National Cancer Institute",
            "terms": NCI_LICENSE,
        },
        {
            "source": "Consumer Health Vocabulary (CHV)",
            "publisher": "UMLS CHV / Medibrief Open CHV-Aligned Lexicon",
            "terms": (
                UMLS_CHV_LICENSE
                if (local_chv_tsv and local_chv_tsv.exists())
                else OPEN_CHV_LICENSE
            ),
        },
    ]

    manifest = KBManifest(
        built_at_utc=datetime.now(UTC).isoformat(),
        total_documents=len(documents),
        total_chunks=len(chunks),
        counts_by_source=dict(doc_counts),
        chunk_counts_by_source=dict(chunk_counts),
        licenses=licenses,
        notes=[
            (
                "All KB artifacts are stored locally in .gitignored ./data/kb/ "
                "(never redistributed raw)."
            ),
            (
                "Every chunk carries is_educational_only=True and cannot override "
                "patient ReportIR facts."
            ),
        ],
    )

    docs_path = output_dir / "documents.jsonl"
    chunks_path = output_dir / "chunks.jsonl"
    manifest_path = output_dir / "manifest.json"

    with docs_path.open("w", encoding="utf-8") as fh:
        for d in documents:
            fh.write(d.model_dump_json() + "\n")

    with chunks_path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(c.model_dump_json() + "\n")

    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return documents, chunks, manifest


def load_kb_chunks(chunks_path: Path) -> list[KBChunk]:
    """Load persisted KBChunk records from local chunks.jsonl."""
    chunks: list[KBChunk] = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                chunks.append(KBChunk.model_validate_json(stripped))
    return chunks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Medibrief AI's local trusted medical KB (MedlinePlus, NCI, CHV)."
    )
    parser.add_argument("--out", type=Path, default=Path("./data/kb"))
    parser.add_argument("--chv-tsv", type=Path, default=None)
    parser.add_argument("--medlineplus-xml", type=Path, default=None)
    parser.add_argument("--nci-json", type=Path, default=None)
    parser.add_argument("--max-topics", type=int, default=120)
    args = parser.parse_args(argv)

    _, _, manifest = build_local_kb(
        args.out,
        local_medlineplus_xml=args.medlineplus_xml,
        local_nci_json=args.nci_json,
        local_chv_tsv=args.chv_tsv,
        max_medlineplus_topics=args.max_topics,
    )
    print(json.dumps(manifest.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
