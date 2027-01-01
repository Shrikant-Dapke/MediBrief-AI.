"""MedlinePlus Connect (LOINC API) and MedlinePlus Health Topics XML local ingestors.

Uses official U.S. National Library of Medicine public endpoints and XML distributions:
- MedlinePlus Connect JSON API keyed by LOINC (2.16.840.1.113883.6.1)
- MedlinePlus Health Topics compressed XML (parsed safely with defusedxml)

Attribution & Licensing (LICENSES.md):
- Content sourced from MedlinePlus, U.S. National Library of Medicine (Public Domain;
  embedded third-party links/materials remain subject to original copyright notices).
- Downloaded artifacts stay locally in .gitignored ./data/kb/ (never redistributed raw in Git).
"""

from __future__ import annotations

import io
import logging
import re
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import defusedxml.ElementTree as ET
import httpx

from medibrief.kb.chunker import clean_html_to_text
from medibrief.kb.schemas import KBDocument, SourceType
from medibrief.terms.loinc import LoincRegistry

logger = logging.getLogger(__name__)

MEDLINEPLUS_CONNECT_URL = "https://connect.medlineplus.gov/service"
MEDLINEPLUS_XML_INDEX_URL = "https://medlineplus.gov/xml.html"
MEDLINEPLUS_LOINC_OID = "2.16.840.1.113883.6.1"
MEDLINEPLUS_PUBLISHER = "U.S. National Library of Medicine (MedlinePlus)"
MEDLINEPLUS_LICENSE = (
    "U.S. National Library of Medicine / MedlinePlus Public Domain "
    "(attribution required; verify embedded third-party notices per page; local cache only)."
)

# Priority MedlinePlus Health Topic keywords relevant to lab, metabolic, thyroid, cardiac,
# hematologic, hepatic, renal, and diagnostic report explanations.
DEFAULT_TOPIC_KEYWORDS: tuple[str, ...] = (
    "anemia",
    "blood sugar",
    "cholesterol",
    "chronic kidney",
    "cirrhosis",
    "complete blood count",
    "crohn",
    "diabetes",
    "electrolyte",
    "fatty liver",
    "gallstone",
    "gout",
    "graves",
    "hashimoto",
    "heart attack",
    "hepatitis",
    "hodgkin",
    "hyperkalemia",
    "hyperthyroidism",
    "hypoglycemia",
    "hypothyroidism",
    "iron",
    "jaundice",
    "kidney disease",
    "kidney tests",
    "laboratory tests",
    "leukemia",
    "liver diseases",
    "liver function",
    "lymphoma",
    "metabolic syndrome",
    "pancreatitis",
    "platelet",
    "potassium",
    "prediabetes",
    "sodium",
    "thyroid",
    "triglycerides",
    "vitamin b12",
    "vitamin d",
    "folic acid",
    "calcium",
    "magnesium",
    "a1c",
    "blood pressure",
    "barrett",
    "gilbert",
    "biopsy",
    "blood thinner",
    "coagulation",
    "inflammation",
)

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def canonicalize_medlineplus_url(raw_url: str | None) -> str | None:
    """Strip utm_* tracking query parameters to produce a stable canonical MedlinePlus URL."""
    if not raw_url or not raw_url.strip():
        return None
    parts = urlsplit(raw_url.strip())
    return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


def _slugify(value: str) -> str:
    return _SLUG_RE.sub("-", value.lower()).strip("-")[:80] or "entry"


def _extract_iso_date(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    # Handle ISO timestamps ("2027-01-01T09:35:37Z") or US MM/DD/YYYY dates ("04/22/2024").
    m_iso = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
    if m_iso:
        return m_iso.group(1)
    m_us = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", text)
    if m_us:
        mm, dd, yyyy = int(m_us.group(1)), int(m_us.group(2)), int(m_us.group(3))
        return f"{yyyy:04d}-{mm:02d}-{dd:02d}"
    return text


def parse_medlineplus_connect_json(
    payload: dict[str, Any],
    *,
    loinc_code: str,
    aliases: list[str] | None = None,
    ingested_at_utc: str | None = None,
) -> list[KBDocument]:
    """Parse a single MedlinePlus Connect JSON response into normalized KBDocuments."""
    feed = payload.get("feed") or {}
    author_name = (
        ((feed.get("author") or {}).get("name") or {}).get("_value") or MEDLINEPLUS_PUBLISHER
    )
    if "MedlinePlus" not in author_name:
        publisher = f"{author_name} (MedlinePlus)"
    else:
        publisher = author_name

    feed_updated = _extract_iso_date((feed.get("updated") or {}).get("_value"))
    now_utc = ingested_at_utc or datetime.now(UTC).isoformat()
    docs: list[KBDocument] = []

    for entry in feed.get("entry") or []:
        title = str((entry.get("title") or {}).get("_value") or "").strip()
        summary_html = str((entry.get("summary") or {}).get("_value") or "").strip()
        clean_text = clean_html_to_text(summary_html)
        if not title or not clean_text:
            continue

        links = entry.get("link") or []
        raw_href = links[0].get("href") if links and isinstance(links[0], dict) else None
        canonical_url = canonicalize_medlineplus_url(raw_href)
        entry_updated = (
            _extract_iso_date((entry.get("updated") or {}).get("_value")) or feed_updated
        )

        url_slug = _slugify(canonical_url.split("/")[-1]) if canonical_url else _slugify(title)
        doc_id = f"medlineplus_connect:{url_slug}"

        docs.append(
            KBDocument(
                doc_id=doc_id,
                source_id="nlm-medlineplus-connect",
                source_type=SourceType.MEDLINEPLUS_CONNECT,
                title=title,
                publisher=publisher,
                source_url=canonical_url,
                published_or_updated_date=entry_updated,
                license_notice=MEDLINEPLUS_LICENSE,
                content_text=clean_text,
                loinc_codes=[loinc_code],
                aliases=list(dict.fromkeys([title, *(aliases or [])])),
                category="lab_test",
                ingested_at_utc=now_utc,
            )
        )
    return docs


def fetch_medlineplus_connect_for_catalog(
    *,
    loinc_registry: LoincRegistry | None = None,
    http_client: httpx.Client | None = None,
    request_delay_seconds: float = 0.12,
) -> list[KBDocument]:
    """Fetch official MedlinePlus Connect lab test pages for all LOINC codes in LoincRegistry."""
    reg = loinc_registry or LoincRegistry()
    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=20.0,
        follow_redirects=True,
        headers={"User-Agent": "MedibriefAI-Research-KB/0.1 (educational prototype)"},
    )
    now_utc = datetime.now(UTC).isoformat()
    merged_by_id: dict[str, KBDocument] = {}

    try:
        for entry in reg._entries:
            params = {
                "mainSearchCriteria.v.cs": MEDLINEPLUS_LOINC_OID,
                "mainSearchCriteria.v.c": entry.loinc,
                "knowledgeResponseType": "application/json",
            }
            try:
                resp = client.get(MEDLINEPLUS_CONNECT_URL, params=params)
                if resp.status_code != 200:
                    logger.warning(
                        "MedlinePlus Connect returned HTTP %s for LOINC %s",
                        resp.status_code,
                        entry.loinc,
                    )
                    continue
                payload = resp.json()
            except Exception as exc:
                logger.warning("MedlinePlus Connect failed for LOINC %s: %s", entry.loinc, exc)
                continue

            docs = parse_medlineplus_connect_json(
                payload,
                loinc_code=entry.loinc,
                aliases=[entry.canonical_name, *entry.aliases],
                ingested_at_utc=now_utc,
            )
            for doc in docs:
                existing = merged_by_id.get(doc.doc_id)
                if existing is None:
                    merged_by_id[doc.doc_id] = doc
                else:
                    merged_by_id[doc.doc_id] = existing.model_copy(
                        update={
                            "loinc_codes": list(
                                dict.fromkeys([*existing.loinc_codes, *doc.loinc_codes])
                            ),
                            "aliases": list(dict.fromkeys([*existing.aliases, *doc.aliases])),
                        }
                    )
            if request_delay_seconds > 0:
                time.sleep(request_delay_seconds)
    finally:
        if owns_client:
            client.close()

    return list(merged_by_id.values())


def parse_medlineplus_topics_xml_bytes(
    xml_bytes: bytes,
    *,
    topic_keywords: tuple[str, ...] | None = DEFAULT_TOPIC_KEYWORDS,
    max_topics: int = 120,
    ingested_at_utc: str | None = None,
) -> list[KBDocument]:
    """Parse MedlinePlus Health Topics XML (plain XML or ZIP) safely via defusedxml."""
    raw_xml = xml_bytes
    if xml_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(xml_bytes)) as zf:
            xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
            if not xml_names:
                return []
            raw_xml = zf.read(xml_names[0])

    root = ET.fromstring(raw_xml)
    now_utc = ingested_at_utc or datetime.now(UTC).isoformat()
    keywords_lower = tuple(k.lower() for k in topic_keywords) if topic_keywords else None
    docs: list[KBDocument] = []

    for topic in root.findall(".//health-topic"):
        lang = (topic.attrib.get("language") or "English").strip().lower()
        if lang != "english":
            continue

        title = (topic.attrib.get("title") or "").strip()
        topic_id = (topic.attrib.get("id") or _slugify(title)).strip()
        url = canonicalize_medlineplus_url(topic.attrib.get("url"))
        created_date = _extract_iso_date(topic.attrib.get("date-created"))

        also_called = [
            (el.text or "").strip()
            for el in topic.findall("also-called")
            if (el.text or "").strip()
        ]
        mesh_terms = [
            (el.text or "").strip()
            for el in topic.findall(".//mesh-heading/descriptor")
            if (el.text or "").strip()
        ]
        summary_el = topic.find("full-summary")
        summary_html = (summary_el.text or "") if summary_el is not None else ""
        clean_text = clean_html_to_text(summary_html)
        if not title or not clean_text:
            continue

        if keywords_lower is not None:
            haystack = " ".join([title, *also_called, *mesh_terms]).lower()
            if not any(kw in haystack for kw in keywords_lower):
                continue

        docs.append(
            KBDocument(
                doc_id=f"medlineplus_topic:{topic_id}",
                source_id="nlm-medlineplus-topics",
                source_type=SourceType.MEDLINEPLUS_TOPIC,
                title=title,
                publisher=MEDLINEPLUS_PUBLISHER,
                source_url=url,
                published_or_updated_date=created_date,
                license_notice=MEDLINEPLUS_LICENSE,
                content_text=clean_text,
                aliases=list(dict.fromkeys([title, *also_called, *mesh_terms])),
                category="clinical_topic",
                ingested_at_utc=now_utc,
            )
        )
        if len(docs) >= max_topics:
            break

    return docs


def fetch_medlineplus_topics_xml(
    *,
    local_xml_or_zip: Path | None = None,
    cache_zip_path: Path | None = None,
    topic_keywords: tuple[str, ...] | None = DEFAULT_TOPIC_KEYWORDS,
    max_topics: int = 120,
    http_client: httpx.Client | None = None,
) -> list[KBDocument]:
    """Load MedlinePlus Health Topics XML from a local file or fetch latest official NLM ZIP."""
    if local_xml_or_zip is not None and local_xml_or_zip.exists():
        return parse_medlineplus_topics_xml_bytes(
            local_xml_or_zip.read_bytes(),
            topic_keywords=topic_keywords,
            max_topics=max_topics,
        )

    if cache_zip_path is not None and cache_zip_path.exists():
        return parse_medlineplus_topics_xml_bytes(
            cache_zip_path.read_bytes(),
            topic_keywords=topic_keywords,
            max_topics=max_topics,
        )

    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=30.0,
        follow_redirects=True,
        headers={"User-Agent": "MedibriefAI-Research-KB/0.1 (educational prototype)"},
    )
    try:
        idx_resp = client.get(MEDLINEPLUS_XML_INDEX_URL)
        idx_resp.raise_for_status()
        zip_links = re.findall(
            r'https?://medlineplus\.gov/xml/mplus_topics_compressed_[^"\'<>]+\.zip',
            idx_resp.text,
        )
        if not zip_links:
            logger.warning("Could not find compressed MedlinePlus XML link on xml.html")
            return []
        zip_resp = client.get(zip_links[0])
        zip_resp.raise_for_status()
        if cache_zip_path is not None:
            cache_zip_path.parent.mkdir(parents=True, exist_ok=True)
            cache_zip_path.write_bytes(zip_resp.content)
        return parse_medlineplus_topics_xml_bytes(
            zip_resp.content,
            topic_keywords=topic_keywords,
            max_topics=max_topics,
        )
    except Exception as exc:
        logger.warning("Failed to fetch MedlinePlus Health Topics XML: %s", exc)
        return []
    finally:
        if owns_client:
            client.close()
