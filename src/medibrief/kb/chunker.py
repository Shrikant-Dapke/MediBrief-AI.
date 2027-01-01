"""HTML cleaning and deterministic sentence-aware chunking for local medical KB documents."""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

from medibrief.kb.schemas import KBChunk, KBDocument

_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_WORD_RE = re.compile(r"\S+")


def estimate_token_count(text: str) -> int:
    """Fast deterministic approximation of subword token count (~1.3x word count)."""
    words = _WORD_RE.findall(text)
    if not words:
        return 1
    return max(1, int(round(len(words) * 1.3)))


def clean_html_to_text(raw_html: str) -> str:
    """Convert MedlinePlus/NCI HTML fragments into clean readable plain text."""
    if not raw_html or not raw_html.strip():
        return ""
    if "<" not in raw_html and ">" not in raw_html:
        return _normalize_whitespace(raw_html)

    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # Preserve heading and list item breaks so section semantics survive chunking.
    for heading in soup.find_all(["h1", "h2", "h3", "h4"]):
        heading.insert_before("\n\n")
        heading.insert_after(":\n")
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
    for p in soup.find_all(["p", "br", "div"]):
        p.insert_after("\n")

    text = soup.get_text(separator=" ")
    return _normalize_whitespace(text)


def _normalize_whitespace(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\u00a0", " ").replace("\u202f", " ")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.splitlines()]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def chunk_kb_document(
    doc: KBDocument,
    *,
    max_tokens: int = 340,
    overlap_sentences: int = 1,
) -> list[KBChunk]:
    """Split a KBDocument into deterministic, stable-ID evidence passages."""
    text = _normalize_whitespace(doc.content_text)
    if not text:
        return []

    # Short entries (e.g., NCI definitions, CHV mappings, compact summaries) remain a single chunk.
    if estimate_token_count(text) <= max_tokens:
        return [
            KBChunk(
                chunk_id=f"{doc.doc_id}#c0",
                doc_id=doc.doc_id,
                source_id=doc.source_id,
                source_type=doc.source_type,
                title=doc.title,
                publisher=doc.publisher,
                source_url=doc.source_url,
                published_or_updated_date=doc.published_or_updated_date,
                license_notice=doc.license_notice,
                text=text,
                chunk_index=0,
                token_count=estimate_token_count(text),
                loinc_codes=list(doc.loinc_codes),
                umls_cuis=list(doc.umls_cuis),
                aliases=list(doc.aliases),
                category=doc.category,
            )
        ]

    # Split into sentence-like units across paragraphs.
    units: list[str] = []
    for para in text.split("\n\n"):
        para_clean = para.strip()
        if not para_clean:
            continue
        if estimate_token_count(para_clean) <= max_tokens:
            units.append(para_clean)
        else:
            for sent in _SENTENCE_SPLIT_RE.split(para_clean):
                s = sent.strip()
                if s:
                    units.append(s)

    chunks: list[KBChunk] = []
    current_units: list[str] = []
    current_tokens = 0

    def _flush() -> None:
        nonlocal current_units, current_tokens
        if not current_units:
            return
        body = "\n".join(current_units).strip()
        if not body:
            return
        idx = len(chunks)
        chunks.append(
            KBChunk(
                chunk_id=f"{doc.doc_id}#c{idx}",
                doc_id=doc.doc_id,
                source_id=doc.source_id,
                source_type=doc.source_type,
                title=doc.title,
                publisher=doc.publisher,
                source_url=doc.source_url,
                published_or_updated_date=doc.published_or_updated_date,
                license_notice=doc.license_notice,
                text=body,
                chunk_index=idx,
                token_count=estimate_token_count(body),
                loinc_codes=list(doc.loinc_codes),
                umls_cuis=list(doc.umls_cuis),
                aliases=list(doc.aliases),
                category=doc.category,
            )
        )
        if overlap_sentences > 0 and len(current_units) > overlap_sentences:
            current_units = current_units[-overlap_sentences:]
            current_tokens = sum(estimate_token_count(u) for u in current_units)
        else:
            current_units = []
            current_tokens = 0

    for unit in units:
        u_toks = estimate_token_count(unit)
        if current_units and (current_tokens + u_toks) > max_tokens:
            _flush()
        # Handle unusually long single unit by word slicing.
        if u_toks > max_tokens:
            words = unit.split()
            word_cap = max(40, int(max_tokens / 1.3))
            for i in range(0, len(words), word_cap):
                part = " ".join(words[i : i + word_cap]).strip()
                if part:
                    current_units.append(part)
                    current_tokens += estimate_token_count(part)
                    if current_tokens >= max_tokens:
                        _flush()
        else:
            current_units.append(unit)
            current_tokens += u_toks

    _flush()
    return chunks
