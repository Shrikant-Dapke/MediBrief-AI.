"""National Cancer Institute (NCI) Dictionary of Cancer Terms local KB ingestor.

Queries the official public NCI Glossary API v1 (`webapis.cancer.gov/glossary/v1/`)
for patient-facing pathology, hematology, oncology, and clinical terminology definitions.
Preserves exact term IDs, canonical Cancer.gov URLs, and honest date provenance
(NCI Glossary v1 does not emit per-term updated dates, so published_or_updated_date
is left explicitly as None rather than fabricated).
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from medibrief.kb.chunker import clean_html_to_text
from medibrief.kb.schemas import KBDocument, SourceType

logger = logging.getLogger(__name__)

NCI_GLOSSARY_SEARCH_BASE = (
    "https://webapis.cancer.gov/glossary/v1/Terms/search/Cancer.gov/Patient/en"
)
NCI_TERM_CANONICAL_BASE = "https://www.cancer.gov/publications/dictionaries/cancer-terms/def"
NCI_PUBLISHER = "National Cancer Institute (NCI Dictionary of Cancer Terms)"
NCI_LICENSE = (
    "U.S. National Cancer Institute Public Glossary API "
    "(attribution required; verify per-term notices; local cache only)."
)

# High-value patient-facing pathology, hematology, lab, imaging, and oncology terms.
DEFAULT_NCI_TERMS: tuple[str, ...] = (
    "biopsy",
    "anemia",
    "benign",
    "malignant",
    "metastasis",
    "carcinoma",
    "lymphoma",
    "Hodgkin lymphoma",
    "non-Hodgkin lymphoma",
    "leukemia",
    "leukocyte",
    "neutropenia",
    "thrombocytopenia",
    "platelet",
    "hemoglobin",
    "hematocrit",
    "red blood cell",
    "white blood cell",
    "ferritin",
    "bilirubin",
    "creatinine",
    "albumin",
    "electrolyte",
    "potassium",
    "calcium",
    "glucose",
    "cholesterol",
    "triglyceride",
    "thyroid",
    "thyroid-stimulating hormone",
    "biomarker",
    "tumor marker",
    "lymph node",
    "nodule",
    "lesion",
    "cyst",
    "polyp",
    "inflammation",
    "fibrosis",
    "cirrhosis",
    "hepatitis",
    "steatosis",
    "jaundice",
    "hematology",
    "pathology",
    "cytology",
    "histology",
    "radiology",
    "ultrasound",
    "CT scan",
    "MRI",
    "prognosis",
    "remission",
    "neuropathy",
    "hyperkalemia",
    "hypoglycemia",
    "hyperglycemia",
    "hypothyroidism",
    "hyperthyroidism",
    "anticoagulant",
)


def parse_nci_term_record(
    record: dict[str, Any],
    *,
    ingested_at_utc: str | None = None,
) -> KBDocument | None:
    """Convert one NCI Glossary API v1 result JSON dict into a KBDocument."""
    term_id = record.get("termId")
    name = str(record.get("termName") or "").strip()
    definition_obj = record.get("definition") or {}
    raw_def = str(definition_obj.get("text") or definition_obj.get("html") or "").strip()
    clean_def = clean_html_to_text(raw_def)
    if not term_id or not name or not clean_def:
        return None

    pretty = str(record.get("prettyUrlName") or "").strip()
    source_url = f"{NCI_TERM_CANONICAL_BASE}/{pretty}" if pretty else None
    pron = ((record.get("pronunciation") or {}).get("key") or "").strip()
    content = f"{name} {pron}: {clean_def}" if pron else f"{name}: {clean_def}"

    aliases: list[str] = [name]
    for alias in record.get("aliases") or []:
        if isinstance(alias, dict) and alias.get("name"):
            aliases.append(str(alias["name"]).strip())
        elif isinstance(alias, str) and alias.strip():
            aliases.append(alias.strip())

    now_utc = ingested_at_utc or datetime.now(UTC).isoformat()
    return KBDocument(
        doc_id=f"nci:CDR{term_id}",
        source_id="nci-cancer-terms",
        source_type=SourceType.NCI_DICTIONARY,
        title=name,
        publisher=NCI_PUBLISHER,
        source_url=source_url,
        # NCI Glossary API v1 does not provide a per-term revision date; never fabricate one.
        published_or_updated_date=None,
        license_notice=NCI_LICENSE,
        content_text=content,
        aliases=list(dict.fromkeys(aliases)),
        category="nci_terminology",
        ingested_at_utc=now_utc,
    )


def fetch_nci_glossary_terms(
    *,
    terms: tuple[str, ...] = DEFAULT_NCI_TERMS,
    local_json_path: Path | None = None,
    http_client: httpx.Client | None = None,
    request_delay_seconds: float = 0.08,
) -> list[KBDocument]:
    """Fetch patient-facing medical definitions from the official NCI Glossary API v1."""
    if local_json_path is not None and local_json_path.exists():
        raw_list = json.loads(local_json_path.read_text(encoding="utf-8"))
        docs: list[KBDocument] = []
        for item in raw_list:
            parsed = parse_nci_term_record(item)
            if parsed is not None:
                docs.append(parsed)
        return docs

    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=15.0,
        follow_redirects=True,
        headers={"User-Agent": "MedibriefAI-Research-KB/0.1 (educational prototype)"},
    )
    now_utc = datetime.now(UTC).isoformat()
    by_id: dict[str, KBDocument] = {}

    try:
        for query_term in terms:
            encoded = quote(query_term.strip(), safe="")
            url = f"{NCI_GLOSSARY_SEARCH_BASE}/{encoded}"
            record: dict[str, Any] | None = None

            for match_type in ("Exact", "Begins"):
                try:
                    resp = client.get(url, params={"matchType": match_type, "size": 3})
                    if resp.status_code != 200:
                        continue
                    results = (resp.json() or {}).get("results") or []
                    if results:
                        # Prefer exact case-insensitive match when available.
                        exact = next(
                            (
                                r
                                for r in results
                                if str(r.get("termName") or "").strip().lower()
                                == query_term.strip().lower()
                            ),
                            results[0],
                        )
                        record = exact
                        break
                except Exception as exc:
                    logger.warning("NCI Glossary query '%s' failed: %s", query_term, exc)
                    break

            if record is not None:
                doc = parse_nci_term_record(record, ingested_at_utc=now_utc)
                if doc is not None:
                    by_id[doc.doc_id] = doc

            if request_delay_seconds > 0:
                time.sleep(request_delay_seconds)
    finally:
        if owns_client:
            client.close()

    return list(by_id.values())
