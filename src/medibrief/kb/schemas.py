"""Typed provenance, licensing, and chunking schemas for Medibrief AI's local medical KB."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class SourceType(StrEnum):
    """Trusted medical knowledge source families supported by local KB ingestion."""

    MEDLINEPLUS_CONNECT = "medlineplus_connect"
    MEDLINEPLUS_TOPIC = "medlineplus_topic"
    NCI_DICTIONARY = "nci_dictionary"
    CHV_LEXICON = "chv_lexicon"


class KBDocument(BaseModel):
    """Normalized trusted medical knowledge document with mandatory provenance & licensing.

    Every KB record is strictly tagged as general educational information
    (`is_educational_only=True`) and may never override patient-specific report facts.
    """

    doc_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    source_type: SourceType
    title: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    source_url: str | None = None
    published_or_updated_date: str | None = None
    license_notice: str = Field(min_length=1)
    content_text: str = Field(min_length=1)
    loinc_codes: list[str] = Field(default_factory=list)
    umls_cuis: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    category: str = "general"
    is_educational_only: Literal[True] = True
    ingested_at_utc: str = ""


class KBChunk(BaseModel):
    """Individually retrievable evidence passage with stable IDs and full source attribution."""

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    source_type: SourceType
    title: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    source_url: str | None = None
    published_or_updated_date: str | None = None
    license_notice: str = Field(min_length=1)
    text: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    token_count: int = Field(ge=1)
    loinc_codes: list[str] = Field(default_factory=list)
    umls_cuis: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    category: str = "general"
    is_educational_only: Literal[True] = True


class KBManifest(BaseModel):
    """Provenance and licensing audit manifest written alongside local KB artifacts."""

    schema_version: str = "1.0"
    built_at_utc: str
    total_documents: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    counts_by_source: dict[str, int] = Field(default_factory=dict)
    chunk_counts_by_source: dict[str, int] = Field(default_factory=dict)
    licenses: list[dict[str, str]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
