"""Unit and offline integration tests for Milestone 3 local medical KB ingestion."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx

from medibrief.kb.builder import build_local_kb, load_kb_chunks
from medibrief.kb.chunker import chunk_kb_document, clean_html_to_text, estimate_token_count
from medibrief.kb.chv import (
    OPEN_CHV_LICENSE,
    UMLS_CHV_LICENSE,
    build_open_chv_aligned_documents,
    load_official_chv_flatfile,
)
from medibrief.kb.medlineplus import (
    MEDLINEPLUS_LICENSE,
    canonicalize_medlineplus_url,
    fetch_medlineplus_connect_for_catalog,
    parse_medlineplus_connect_json,
    parse_medlineplus_topics_xml_bytes,
)
from medibrief.kb.nci import (
    NCI_LICENSE,
    fetch_nci_glossary_terms,
    parse_nci_term_record,
)
from medibrief.kb.schemas import KBDocument, SourceType
from medibrief.terms.loinc import LoincEntry, LoincRegistry


def test_clean_html_and_deterministic_chunking() -> None:
    html = (
        "<h2>What is an ALT Blood Test?</h2>"
        "<p>ALT is an enzyme found mostly in the liver.</p>"
        "<ul><li>Checks liver cell irritation</li><li>Part of an LFT panel</li></ul>"
        "<script>alert('ignore');</script>"
    )
    cleaned = clean_html_to_text(html)
    assert "What is an ALT Blood Test?" in cleaned
    assert "Checks liver cell irritation" in cleaned
    assert "alert" not in cleaned

    # Create a multi-paragraph document exceeding max_tokens to exercise multi-chunking.
    long_para = " ".join(["Alanine aminotransferase measures liver enzyme activity."] * 35)
    doc = KBDocument(
        doc_id="medlineplus_connect:alt-blood-test",
        source_id="nlm-medlineplus-connect",
        source_type=SourceType.MEDLINEPLUS_CONNECT,
        title="ALT Blood Test",
        publisher="U.S. National Library of Medicine (MedlinePlus)",
        source_url="https://medlineplus.gov/lab-tests/alt-blood-test",
        published_or_updated_date="2026-05-10",
        license_notice=MEDLINEPLUS_LICENSE,
        content_text=f"{long_para}\n\n{long_para}",
        loinc_codes=["1742-6"],
        aliases=["ALT", "SGPT"],
        category="lab_test",
    )
    chunks_a = chunk_kb_document(doc, max_tokens=160)
    chunks_b = chunk_kb_document(doc, max_tokens=160)

    assert len(chunks_a) >= 2
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert chunks_a[0].chunk_id == "medlineplus_connect:alt-blood-test#c0"
    assert chunks_a[1].chunk_id == "medlineplus_connect:alt-blood-test#c1"
    for c in chunks_a:
        assert c.doc_id == doc.doc_id
        assert c.source_id == "nlm-medlineplus-connect"
        assert c.publisher == doc.publisher
        assert c.source_url == doc.source_url
        assert c.published_or_updated_date == "2026-05-10"
        assert c.is_educational_only is True
        assert c.token_count == estimate_token_count(c.text)


def test_medlineplus_connect_parsing_and_url_canonicalization() -> None:
    assert (
        canonicalize_medlineplus_url(
            "https://medlineplus.gov/lab-tests/alt-blood-test/?utm_source=mplusconnect&utm_medium=api"
        )
        == "https://medlineplus.gov/lab-tests/alt-blood-test"
    )
    assert canonicalize_medlineplus_url(None) is None

    payload: dict[str, Any] = {
        "feed": {
            "author": {"name": {"_value": "U.S. National Library of Medicine"}},
            "updated": {"_value": "2026-08-15T12:00:00Z"},
            "entry": [
                {
                    "title": {"_value": "ALT Blood Test"},
                    "link": [
                        {
                            "href": "https://medlineplus.gov/lab-tests/alt-blood-test/?utm_source=mplusconnect"
                        }
                    ],
                    "updated": {"_value": "2026-08-10T00:00:00Z"},
                    "summary": {
                        "_value": (
                            "<p>An <b>ALT blood test</b> measures alanine aminotransferase.</p>"
                        )
                    },
                }
            ],
        }
    }
    docs = parse_medlineplus_connect_json(payload, loinc_code="1742-6", aliases=["SGPT", "ALT"])
    assert len(docs) == 1
    doc = docs[0]
    assert doc.doc_id == "medlineplus_connect:alt-blood-test"
    assert doc.source_id == "nlm-medlineplus-connect"
    assert doc.source_url == "https://medlineplus.gov/lab-tests/alt-blood-test"
    assert doc.published_or_updated_date == "2026-08-10"
    assert "1742-6" in doc.loinc_codes
    assert "SGPT" in doc.aliases
    assert doc.is_educational_only is True


def test_medlineplus_connect_merges_shared_pages_and_survives_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        code = request.url.params.get("mainSearchCriteria.v.c")
        if code == "9999-9":
            return httpx.Response(500, text="server error")
        return httpx.Response(
            200,
            json={
                "feed": {
                    "author": {"name": {"_value": "U.S. National Library of Medicine"}},
                    "updated": {"_value": "2026-09-01T00:00:00Z"},
                    "entry": [
                        {
                            "title": {"_value": "Liver Function Tests"},
                            "link": [
                                {"href": "https://medlineplus.gov/lab-tests/liver-function-tests/"}
                            ],
                            "summary": {
                                "_value": "<p>Liver tests check enzymes like ALT and AST.</p>"
                            },
                        }
                    ],
                }
            },
        )

    reg = LoincRegistry.__new__(LoincRegistry)
    reg._entries = [
        LoincEntry(loinc="1742-6", canonical_name="ALT", analyte_key="alt", aliases=["SGPT"]),
        LoincEntry(loinc="1920-8", canonical_name="AST", analyte_key="ast", aliases=["SGOT"]),
        LoincEntry(loinc="9999-9", canonical_name="ErrorTest", analyte_key="err", aliases=[]),
    ]
    client = httpx.Client(transport=httpx.MockTransport(handler))
    docs = fetch_medlineplus_connect_for_catalog(
        loinc_registry=reg,
        http_client=client,
        request_delay_seconds=0.0,
    )
    assert len(docs) == 1
    assert set(docs[0].loinc_codes) == {"1742-6", "1920-8"}
    assert "SGPT" in docs[0].aliases
    assert "SGOT" in docs[0].aliases


def test_medlineplus_topics_xml_plain_and_zip() -> None:
    xml_body = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<health-topics total="2" date-generated="08/01/2026">\n'
        b'  <health-topic id="6175" title="Hypothyroidism" language="English"\n'
        b'                url="https://medlineplus.gov/hypothyroidism.html"\n'
        b'                date-created="04/22/2024">\n'
        b"    <also-called>Underactive thyroid</also-called>\n"
        b"    <mesh-heading><descriptor>Hypothyroidism</descriptor></mesh-heading>\n"
        b"    <full-summary>&lt;p&gt;Hypothyroidism means your thyroid gland does not "
        b"make enough hormones.&lt;/p&gt;</full-summary>\n"
        b"  </health-topic>\n"
        b'  <health-topic id="9999" title="Hipotiroidismo" language="Spanish"\n'
        b'                url="https://medlineplus.gov/spanish/hypothyroidism.html"\n'
        b'                date-created="04/22/2024">\n'
        b"    <full-summary>&lt;p&gt;Spanish entry skipped.&lt;/p&gt;</full-summary>\n"
        b"  </health-topic>\n"
        b"</health-topics>\n"
    )
    docs_plain = parse_medlineplus_topics_xml_bytes(xml_body, topic_keywords=("hypothyroidism",))
    assert len(docs_plain) == 1
    assert docs_plain[0].doc_id == "medlineplus_topic:6175"
    assert docs_plain[0].published_or_updated_date == "2024-04-22"
    assert "Underactive thyroid" in docs_plain[0].aliases
    assert docs_plain[0].source_id == "nlm-medlineplus-topics"

    # Also test ZIP-compressed XML input.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mplus_topics_test.xml", xml_body)
    docs_zip = parse_medlineplus_topics_xml_bytes(
        buf.getvalue(),
        topic_keywords=("hypothyroidism",),
    )
    assert len(docs_zip) == 1
    assert docs_zip[0].doc_id == "medlineplus_topic:6175"


def test_nci_glossary_parsing_never_fabricates_date() -> None:
    record = {
        "termId": 45164,
        "termName": "biopsy",
        "prettyUrlName": "biopsy",
        "pronunciation": {"key": "(BY-op-see)"},
        "definition": {"text": "The removal of cells or tissues for examination by a pathologist."},
    }
    doc = parse_nci_term_record(record)
    assert doc is not None
    assert doc.doc_id == "nci:CDR45164"
    assert doc.source_id == "nci-cancer-terms"
    assert doc.source_url == "https://www.cancer.gov/publications/dictionaries/cancer-terms/def/biopsy"
    assert doc.published_or_updated_date is None
    assert doc.license_notice == NCI_LICENSE
    assert doc.is_educational_only is True

    # Mock HTTP fetch
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [record]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    fetched = fetch_nci_glossary_terms(
        terms=("biopsy",),
        http_client=client,
        request_delay_seconds=0.0,
    )
    assert len(fetched) == 1
    assert fetched[0].doc_id == "nci:CDR45164"


def test_chv_open_and_official_tsv_loaders(tmp_path: Path) -> None:
    open_docs = build_open_chv_aligned_documents()
    assert len(open_docs) >= 20
    assert all(d.source_id == "medibrief-chv-open" for d in open_docs)
    assert all(d.license_notice == OPEN_CHV_LICENSE for d in open_docs)
    assert any("1742-6" in d.loinc_codes for d in open_docs)

    tsv_path = tmp_path / "CHV_concepts_terms_flatfile_sample.tsv"
    tsv_path.write_text(
        "CUI\tterm\tchv_preferred_name\tumls_preferred_name\n"
        "C0015695\tfatty liver\tfatty liver\tFatty Liver\n"
        "C0015695\thepatic steatosis\tfatty liver\tFatty Liver\n",
        encoding="utf-8",
    )
    official_docs = load_official_chv_flatfile(tsv_path)
    assert len(official_docs) == 1
    assert official_docs[0].doc_id == "chv_umls:C0015695"
    assert official_docs[0].source_id == "umls-chv"
    assert official_docs[0].license_notice == UMLS_CHV_LICENSE
    assert official_docs[0].published_or_updated_date is None
    assert "hepatic steatosis" in official_docs[0].aliases


def test_build_local_kb_offline_roundtrip(tmp_path: Path) -> None:
    xml_path = tmp_path / "topics.xml"
    xml_path.write_text(
        (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<health-topics>\n"
            '  <health-topic id="139" title="Anemia" language="English"\n'
            '                url="https://medlineplus.gov/anemia.html"\n'
            '                date-created="01/15/2025">\n'
            "    <full-summary>Anemia happens when your blood lacks enough healthy "
            "red blood cells.</full-summary>\n"
            "  </health-topic>\n"
            "</health-topics>"
        ),
        encoding="utf-8",
    )
    nci_path = tmp_path / "nci.json"
    nci_path.write_text(
        json.dumps(
            [
                {
                    "termId": 45164,
                    "termName": "biopsy",
                    "prettyUrlName": "biopsy",
                    "definition": {"text": "Removal of cells or tissues for examination."},
                }
            ]
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "kb_out"
    docs, chunks, manifest = build_local_kb(
        out_dir,
        include_medlineplus_connect=False,
        include_medlineplus_topics=True,
        include_nci=True,
        include_open_chv=True,
        local_medlineplus_xml=xml_path,
        local_nci_json=nci_path,
    )
    assert manifest.total_documents == len(docs)
    assert manifest.total_chunks == len(chunks)
    assert manifest.counts_by_source["medlineplus_topic"] == 1
    assert manifest.counts_by_source["nci_dictionary"] == 1
    assert manifest.counts_by_source["chv_lexicon"] >= 20
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "documents.jsonl").exists()

    reloaded = load_kb_chunks(out_dir / "chunks.jsonl")
    assert len(reloaded) == len(chunks)
    assert all(c.is_educational_only is True for c in reloaded)
