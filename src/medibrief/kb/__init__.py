"""Local trusted medical knowledge base ingestion (MedlinePlus, NCI Dictionary, CHV)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from medibrief.kb.chunker import chunk_kb_document, clean_html_to_text, estimate_token_count
from medibrief.kb.chv import build_open_chv_aligned_documents, load_official_chv_flatfile
from medibrief.kb.medlineplus import (
    canonicalize_medlineplus_url,
    fetch_medlineplus_connect_for_catalog,
    fetch_medlineplus_topics_xml,
    parse_medlineplus_connect_json,
    parse_medlineplus_topics_xml_bytes,
)
from medibrief.kb.nci import fetch_nci_glossary_terms, parse_nci_term_record
from medibrief.kb.schemas import KBChunk, KBDocument, KBManifest, SourceType

if TYPE_CHECKING:
    from medibrief.kb.builder import build_local_kb, load_kb_chunks

_BUILDER_EXPORTS = frozenset({"build_local_kb", "load_kb_chunks"})


def __getattr__(name: str) -> Any:
    """Lazy-load builder exports so `python -m medibrief.kb.builder` emits no runpy warning."""
    if name in _BUILDER_EXPORTS:
        from medibrief.kb import builder

        return getattr(builder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "KBChunk",
    "KBDocument",
    "KBManifest",
    "SourceType",
    "build_local_kb",
    "build_open_chv_aligned_documents",
    "canonicalize_medlineplus_url",
    "chunk_kb_document",
    "clean_html_to_text",
    "estimate_token_count",
    "fetch_medlineplus_connect_for_catalog",
    "fetch_medlineplus_topics_xml",
    "fetch_nci_glossary_terms",
    "load_kb_chunks",
    "load_official_chv_flatfile",
    "parse_medlineplus_connect_json",
    "parse_medlineplus_topics_xml_bytes",
    "parse_nci_term_record",
]
