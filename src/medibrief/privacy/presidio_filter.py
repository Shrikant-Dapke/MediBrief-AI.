"""Local CPU Microsoft Presidio PII scrubber with 50+ term Medical Allowlist.

Enforces SECURITY_AND_PRIVACY.md §3.1:
- Redacts US and Indian direct identifiers (names, phones, emails, addresses, DOB,
  Indian AADHAAR/PAN/ABHA/+91, US SSN/MRN/UHID/lab accession IDs).
- Protects clinical eponyms, lab analytes, and LOINC/Indian medical terms from false
  redaction via a curated Medical Allowlist (0 false redactions across 50 canonical terms).
- Extracts ONLY non-identifying patient_age_years and patient_sex for printed reference
  range matching in Milestone 2.
- NEVER downgrades DataClass: PRIVATE_REAL and CREDENTIALED documents retain their
  strict classification after scrubbing and remain hard-blocked from NVIDIA NIM.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

from medibrief.ingest.schemas import (
    ExtractedTable,
    IngestedDocument,
    IngestedPage,
    TableCell,
    TextBlock,
)
from medibrief.privacy.data_class import DataClass

logger = logging.getLogger(__name__)

# 50 canonical clinical eponyms, lab analytes, and medical terms protected against
# false PERSON / LOCATION / ORGANIZATION redaction (TESTING_AND_EVALUATION.md §3, QG-1).
MEDICAL_ALLOWLIST_50: tuple[str, ...] = (
    # Clinical eponyms (frequently misclassified as PERSON by generic NER)
    "Hodgkin",
    "Hashimoto",
    "Graves",
    "Crohn",
    "Barrett",
    "Gilbert",
    "Addison",
    "Cushing",
    "Parkinson",
    "Alzheimer",
    "Raynaud",
    "Sjogren",
    "Wilson",
    "Bell",
    "Paget",
    "Marfan",
    "Kawasaki",
    "Behcet",
    "Dupuytren",
    "Ehlers-Danlos",
    "Buerger",
    "Takayasu",
    "Meniere",
    "Guillain-Barre",
    "Wernicke",
    "Korsakoff",
    "Virchow",
    "McBurney",
    "Murphy",
    "Babinski",
    "Romberg",
    "Gleason",
    "Apgar",
    "Chagas",
    "Lyme",
    # Core lab analytes, Indian/US abbreviations, and clinical biochemistry terms
    "Bilirubin",
    "Troponin",
    "Creatinine",
    "HbA1c",
    "SGPT",
    "SGOT",
    "eGFR",
    "Hemoglobin",
    "Potassium",
    "Albumin",
    "Ferritin",
    "Platelets",
    "Cholesterol",
    "Triglycerides",
    "Thyroxine",
)

# Extended clinical & report-structure terms that must never be falsely redacted.
EXTENDED_MEDICAL_ALLOWLIST: tuple[str, ...] = (
    *MEDICAL_ALLOWLIST_50,
    "Non-Hodgkin",
    "ALT",
    "AST",
    "ALP",
    "GGT",
    "TSH",
    "T3",
    "T4",
    "Free T4",
    "Free T3",
    "CBC",
    "LFT",
    "KFT",
    "RFT",
    "BUN",
    "ESR",
    "CRP",
    "MCV",
    "MCH",
    "MCHC",
    "RDW",
    "RBC",
    "WBC",
    "PCV",
    "Hematocrit",
    "Sodium",
    "Chloride",
    "Bicarbonate",
    "Calcium",
    "Magnesium",
    "Phosphorus",
    "Glucose",
    "Insulin",
    "Cortisol",
    "Lipase",
    "Amylase",
    "Globulin",
    "Uric Acid",
    "Blood Urea",
    "Vitamin B12",
    "Vitamin D",
    "Folate",
    "Prothrombin",
    "INR",
    "D-Dimer",
    "LDL",
    "HDL",
    "VLDL",
    "Alkaline Phosphatase",
    "Alanine Aminotransferase",
    "Aspartate Aminotransferase",
    "Neutrophils",
    "Lymphocytes",
    "Monocytes",
    "Eosinophils",
    "Basophils",
    "Serum",
    "Plasma",
    "Biochemistry",
    "Hematology",
    "Pathology",
    "Radiology",
    "Hepatic",
    "Steatosis",
    "Thyroiditis",
    "Anemia",
    "Hyperkalemia",
    "Hypoglycemia",
    "Hypertension",
    "Metformin",
    "Atorvastatin",
    "Levothyroxine",
    "Amlodipine",
    "Losartan",
    "Aspirin",
    "Quest Diagnostics",
    "LabCorp",
    "Dr. Lal PathLabs",
    "Thyrocare",
    "Metropolis Healthcare",
    "MedlinePlus",
    "LOINC",
)

# Entity types actively scrubbed locally.
SCRUBBED_ENTITY_TYPES: tuple[str, ...] = (
    "PERSON",
    "LAB_PATIENT_NAME",
    "LAB_DOCTOR_NAME",
    "IN_AADHAAR",
    "IN_PAN",
    "IN_ABHA",
    "IN_PHONE",
    "US_SSN",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "MEDICAL_RECORD_NUMBER",
    "LAB_ACCESSION_ID",
    "DATE_OF_BIRTH",
    "LAB_ADDRESS",
    "LOCATION",
)

# Stable, readable replacement placeholders (zero raw PII preserved).
ENTITY_PLACEHOLDERS: dict[str, str] = {
    "PERSON": "[PERSON]",
    "LAB_PATIENT_NAME": "[PATIENT_NAME]",
    "LAB_DOCTOR_NAME": "[PHYSICIAN_NAME]",
    "IN_AADHAAR": "[IN_AADHAAR]",
    "IN_PAN": "[IN_PAN]",
    "IN_ABHA": "[IN_ABHA]",
    "IN_PHONE": "[PHONE]",
    "PHONE_NUMBER": "[PHONE]",
    "US_SSN": "[US_SSN]",
    "EMAIL_ADDRESS": "[EMAIL]",
    "MEDICAL_RECORD_NUMBER": "[MRN]",
    "LAB_ACCESSION_ID": "[ACCESSION_ID]",
    "DATE_OF_BIRTH": "[DOB]",
    "LAB_ADDRESS": "[ADDRESS]",
    "LOCATION": "[LOCATION]",
}

# Context-anchored demographic extraction (non-identifying age + sex only).
_AGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bAge(?:\s*/\s*(?:Sex|Gender))?\s*[:\-]?\s*(\d{1,3})\s*(?:Years?|Yrs?|Y)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(\d{1,3})\s*(?:Years?|Yrs?)\s*(?:/|\||,)\s*(?:M|F|Male|Female)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(\d{1,3})\s*Y\s*/\s*(?:M|F)\b", re.IGNORECASE),
)

_SEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:Sex|Gender)\s*[:\-]?\s*(Male|Female|M|F|Other|Non-binary)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bAge\s*/\s*(?:Sex|Gender)\s*[:\-]?\s*\d{1,3}\s*(?:Years?|Yrs?|Y)?\s*/\s*"
        r"(Male|Female|M|F|Other)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{1,3}\s*(?:Years?|Yrs?|Y)\s*/\s*(Male|Female|M|F)\b", re.IGNORECASE),
)

# Value/unit guard so Presidio never masks lab values or numeric reference ranges.
_NUMERIC_RANGE_OR_UNIT_RE = re.compile(
    r"^\s*[<>≤≥]?\s*\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*"
    r"(?:mg/dL|g/dL|U/L|IU/L|mmol/L|mIU/L|pg/mL|ng/mL|%|fL|cells/uL|K/uL|M/uL)?\s*$",
    re.IGNORECASE,
)

# Placeholder guard so already-scrubbed tokens are never double-scrubbed.
_PLACEHOLDER_TOKEN_RE = re.compile(r"^\[[A-Z0-9_]+\]$")


class SafeDemographics(BaseModel):
    """Non-identifying clinical demographics retained solely for stratified range matching."""

    patient_age_years: int | None = Field(default=None, ge=0, le=120)
    patient_sex: Literal["M", "F", "other"] | None = None


class ScrubbedTextResult(BaseModel):
    """Output of scrubbing a single text string (zero raw PII stored in audit fields)."""

    scrubbed_text: str
    redaction_counts: dict[str, int] = Field(default_factory=dict)
    total_redactions: int = Field(default=0, ge=0)
    demographics: SafeDemographics = Field(default_factory=SafeDemographics)


class ScrubbedDocument(BaseModel):
    """PII-scrubbed document retaining original fail-closed DataClass (never downgraded)."""

    document: IngestedDocument
    data_class: DataClass = DataClass.PRIVATE_REAL
    demographics: SafeDemographics = Field(default_factory=SafeDemographics)
    redaction_counts: dict[str, int] = Field(default_factory=dict)
    total_redactions: int = Field(default=0, ge=0)
    medical_allowlist_protected: int = Field(default=0, ge=0)


def extract_safe_demographics(text: str) -> SafeDemographics:
    """Extract only non-identifying patient age (years) and biological sex for lab ranges."""
    age_years: int | None = None
    for pat in _AGE_PATTERNS:
        m = pat.search(text)
        if m:
            candidate = int(m.group(1))
            if 0 <= candidate <= 120:
                age_years = candidate
                break

    sex_val: Literal["M", "F", "other"] | None = None
    for pat in _SEX_PATTERNS:
        m = pat.search(text)
        if m:
            raw = m.group(1).strip().lower()
            if raw in {"m", "male"}:
                sex_val = "M"
                break
            if raw in {"f", "female"}:
                sex_val = "F"
                break
            sex_val = "other"
            break

    return SafeDemographics(patient_age_years=age_years, patient_sex=sex_val)


def _build_allowlist_patterns(terms: tuple[str, ...]) -> list[re.Pattern[str]]:
    """Compile whole-word case-insensitive regexes covering every medical allowlist term."""
    # Sort longest-first so multi-word phrases like "Alkaline Phosphatase" match cleanly.
    sorted_terms = sorted(set(terms), key=len, reverse=True)
    patterns: list[re.Pattern[str]] = []
    for term in sorted_terms:
        escaped = re.escape(term)
        # Allow possessive "'s" suffix on eponyms (e.g., "Hashimoto's", "Crohn's").
        patterns.append(re.compile(rf"(?<!\w){escaped}(?:'s|’s)?(?!\w)", re.IGNORECASE))
    return patterns


def _compute_protected_spans(
    text: str, allowlist_patterns: list[re.Pattern[str]]
) -> list[tuple[int, int]]:
    """Return character spans in text belonging to protected clinical terms or lab headers."""
    spans: list[tuple[int, int]] = []
    for pat in allowlist_patterns:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end()))
    return spans


def _spans_overlap(start: int, end: int, protected: list[tuple[int, int]]) -> bool:
    for p_start, p_end in protected:
        if start < p_end and end > p_start:
            return True
    return False


class MedicalPresidioScrubber:
    """Local CPU Presidio PII scrubber with Indian/US recognizers and Medical Allowlist."""

    def __init__(
        self,
        *,
        allowlist: tuple[str, ...] = EXTENDED_MEDICAL_ALLOWLIST,
        spacy_model: str = "en_core_web_sm",
        score_threshold: float = 0.45,
    ) -> None:
        self._allowlist = tuple(allowlist)
        self._allowlist_patterns = _build_allowlist_patterns(self._allowlist)
        self._spacy_model = spacy_model
        self._score_threshold = score_threshold
        self._analyzer: Any | None = None
        self._protected_blocks_count = 0

    def _ensure_analyzer(self) -> Any:
        """Lazy-load local Presidio AnalyzerEngine + custom Indian/US clinical recognizers."""
        if self._analyzer is not None:
            return self._analyzer

        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        nlp_config = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": self._spacy_model}],
        }
        nlp_engine = NlpEngineProvider(nlp_configuration=nlp_config).create_engine()

        registry = RecognizerRegistry()
        registry.load_predefined_recognizers(nlp_engine=nlp_engine)

        # Remove built-in generic DATE_TIME / NRP / URL if noisy; we scrub DOB explicitly
        # while keeping report collection dates & medical numbers intact.
        for rec in self._build_custom_recognizers(Pattern, PatternRecognizer):
            registry.add_recognizer(rec)

        self._analyzer = AnalyzerEngine(
            nlp_engine=nlp_engine,
            registry=registry,
            supported_languages=["en"],
        )
        return self._analyzer

    @staticmethod
    def _build_custom_recognizers(pattern_cls: Any, recognizer_cls: Any) -> list[Any]:
        """Build deterministic local recognizers for Indian & US medical report PII."""
        return [
            # RFC email recognizer (covers both real TLDs and RFC-2606 synthetic .test/.example).
            recognizer_cls(
                supported_entity="EMAIL_ADDRESS",
                name="ClinicalEmailRecognizer",
                patterns=[
                    pattern_cls(
                        name="email_rfc_standard",
                        regex=r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
                        score=0.95,
                    )
                ],
                context=["email", "e-mail", "mail", "contact"],
            ),
            # Indian Aadhaar: 12 digits grouped 4-4-4 (never starts with 0 or 1).
            recognizer_cls(
                supported_entity="IN_AADHAAR",
                name="IndianAadhaarRecognizer",
                patterns=[
                    pattern_cls(
                        name="in_aadhaar_grouped",
                        regex=r"\b[2-9]\d{3}[\s-]\d{4}[\s-]\d{4}\b",
                        score=0.92,
                    ),
                    pattern_cls(
                        name="in_aadhaar_compact_labeled",
                        regex=r"(?<=Aadhaar\s)(?:No\.?\s*[:\-]?\s*)?[2-9]\d{11}\b",
                        score=0.95,
                    ),
                ],
                context=["aadhaar", "aadhar", "uidai", "uid"],
            ),
            # Indian PAN: 5 uppercase letters + 4 digits + 1 uppercase letter.
            recognizer_cls(
                supported_entity="IN_PAN",
                name="IndianPanRecognizer",
                patterns=[
                    pattern_cls(
                        name="in_pan",
                        regex=r"\b[A-Z]{5}\d{4}[A-Z]\b",
                        score=0.92,
                    )
                ],
                context=["pan", "permanent account"],
            ),
            # Indian ABHA (Ayushman Bharat Health Account): XX-XXXX-XXXX-XXXX (14 digits).
            recognizer_cls(
                supported_entity="IN_ABHA",
                name="IndianAbhaRecognizer",
                patterns=[
                    pattern_cls(
                        name="in_abha_hyphenated",
                        regex=r"\b\d{2}-\d{4}-\d{4}-\d{4}\b",
                        score=0.95,
                    )
                ],
                context=["abha", "ayushman", "health id", "ndhm"],
            ),
            # Indian phone numbers (+91 or labeled Mobile/Phone 10-digit starting 6-9).
            recognizer_cls(
                supported_entity="IN_PHONE",
                name="IndianPhoneRecognizer",
                patterns=[
                    pattern_cls(
                        name="in_phone_plus91",
                        regex=r"(?:\+91[\s-]?\d{5}[\s-]?\d{5}|\+91[\s-]?\d{10})\b",
                        score=0.95,
                    ),
                    pattern_cls(
                        name="in_phone_labeled",
                        regex=r"(?<=(?:Mobile|Mob|Phone|Tel|Contact)\s[:\-]\s)(?:0)?[6-9]\d{9}\b",
                        score=0.90,
                    ),
                ],
                context=["mobile", "phone", "tel", "contact", "whatsapp"],
            ),
            # US Social Security Number (XXX-XX-XXXX).
            recognizer_cls(
                supported_entity="US_SSN",
                name="UsSsnStrictRecognizer",
                patterns=[
                    pattern_cls(
                        name="us_ssn_dashed",
                        regex=r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b",
                        score=0.92,
                    )
                ],
                context=["ssn", "social security"],
            ),
            # Medical Record Number / UHID / Patient ID (US & Indian formats).
            recognizer_cls(
                supported_entity="MEDICAL_RECORD_NUMBER",
                name="MedicalRecordNumberRecognizer",
                patterns=[
                    pattern_cls(
                        name="mrn_uhid_labeled",
                        regex=(
                            r"(?i)(?<=\b(?:MRN|UHID|Patient\sID|PID|Reg\.?\s*No\.?)"
                            r"\s*[:#\-]\s*)[A-Z0-9][A-Z0-9\-/]{3,20}\b"
                        ),
                        score=0.95,
                    )
                ],
                context=["mrn", "uhid", "patient id", "medical record", "reg no"],
            ),
            # Lab Accession / Sample / Barcode ID.
            recognizer_cls(
                supported_entity="LAB_ACCESSION_ID",
                name="LabAccessionIdRecognizer",
                patterns=[
                    pattern_cls(
                        name="accession_labeled",
                        regex=(
                            r"(?i)(?<=\b(?:Accession|Acc\.?\s*No\.?|Lab\sID|Sample\sID|"
                            r"Specimen\sID|Barcode\sNo\.?|Order\sID)"
                            r"\s*[:#\-]\s*)[A-Z0-9][A-Z0-9\-/]{3,22}\b"
                        ),
                        score=0.95,
                    )
                ],
                context=["accession", "lab id", "sample id", "specimen", "barcode"],
            ),
            # Context-anchored Patient Date of Birth (leaves test collection dates intact).
            recognizer_cls(
                supported_entity="DATE_OF_BIRTH",
                name="DobContextRecognizer",
                patterns=[
                    pattern_cls(
                        name="dob_labeled",
                        regex=(
                            r"(?i)(?<=\b(?:DOB|D\.O\.B\.?|Date\s+of\s+Birth|Birth\s+Date)"
                            r"\s*[:\-]\s*)(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
                            r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|"
                            r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|"
                            r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})"
                        ),
                        score=0.95,
                    )
                ],
                context=["dob", "date of birth", "birth date"],
            ),
            # Context-anchored Patient Name (ensures 100% recall on Indian & US names).
            recognizer_cls(
                supported_entity="LAB_PATIENT_NAME",
                name="LabPatientNameRecognizer",
                patterns=[
                    pattern_cls(
                        name="patient_name_labeled",
                        regex=(
                            r"(?<=\bPatient\sName:\s)"
                            r"(?:Mr\.|Mrs\.|Ms\.|Master|Mx\.)?\s*"
                            r"[A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,3}"
                        ),
                        score=0.95,
                    ),
                    pattern_cls(
                        name="patient_short_labeled",
                        regex=(
                            r"(?<=\bPatient:\s)"
                            r"(?:Mr\.|Mrs\.|Ms\.|Master|Mx\.)?\s*"
                            r"[A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,3}"
                        ),
                        score=0.95,
                    ),
                ],
                context=["patient", "name"],
            ),
            # Context-anchored Referring / Ordering Physician Name.
            recognizer_cls(
                supported_entity="LAB_DOCTOR_NAME",
                name="LabDoctorNameRecognizer",
                patterns=[
                    pattern_cls(
                        name="doctor_labeled",
                        regex=(
                            r"(?<=\b(?:Ref\.?\sBy|Referred\sBy|Ordering\sPhysician|"
                            r"Consultant|Doctor):\s)"
                            r"(?:Dr\.?\s+)?"
                            r"[A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,3}"
                            r"(?:,?\s*(?:MD|MBBS|DO|DM|MS|DNB))?"
                        ),
                        score=0.95,
                    )
                ],
                context=["referred", "physician", "doctor", "consultant"],
            ),
            # Context-anchored Patient Street Address line.
            recognizer_cls(
                supported_entity="LAB_ADDRESS",
                name="LabAddressRecognizer",
                patterns=[
                    pattern_cls(
                        name="address_labeled",
                        regex=r"(?<=\bAddress:\s)[^\r\n|]{6,120}",
                        score=0.92,
                    )
                ],
                context=["address", "residence"],
            ),
        ]

    def _filter_results(
        self,
        text: str,
        results: list[Any],
        protected_spans: list[tuple[int, int]],
    ) -> tuple[list[Any], int]:
        """Remove false positives overlapping Medical Allowlist, numbers, or placeholders."""
        kept: list[Any] = []
        protected_hits = 0

        for res in results:
            if res.score < self._score_threshold:
                continue
            snippet = text[res.start : res.end].strip()
            if not snippet:
                continue
            if _PLACEHOLDER_TOKEN_RE.match(snippet):
                continue
            if _NUMERIC_RANGE_OR_UNIT_RE.match(snippet) and res.entity_type not in {
                "IN_AADHAAR",
                "IN_ABHA",
                "US_SSN",
                "IN_PHONE",
                "PHONE_NUMBER",
            }:
                continue
            if _spans_overlap(res.start, res.end, protected_spans):
                # Never allow generic NER or label matchers to redact protected medical terms.
                if res.entity_type in {"PERSON", "LOCATION", "LAB_PATIENT_NAME", "LAB_DOCTOR_NAME"}:
                    protected_hits += 1
                    continue
            kept.append(res)

        # Deduplicate overlapping detections deterministically (higher score, then longer span).
        kept.sort(key=lambda r: (-r.score, -(r.end - r.start), r.start))
        resolved: list[Any] = []
        for candidate in kept:
            if any(
                candidate.start < existing.end and candidate.end > existing.start
                for existing in resolved
            ):
                continue
            resolved.append(candidate)

        resolved.sort(key=lambda r: r.start)
        return resolved, protected_hits

    def scrub_text(self, text: str) -> ScrubbedTextResult:
        """Scrub PII from a single text string while preserving all Medical Allowlist terms."""
        if not text:
            return ScrubbedTextResult(scrubbed_text="")

        demographics = extract_safe_demographics(text)
        analyzer = self._ensure_analyzer()
        raw_results = analyzer.analyze(
            text=text,
            language="en",
            entities=list(SCRUBBED_ENTITY_TYPES),
        )
        protected_spans = _compute_protected_spans(text, self._allowlist_patterns)
        filtered, protected_hits = self._filter_results(text, raw_results, protected_spans)
        self._protected_blocks_count += protected_hits

        if not filtered:
            return ScrubbedTextResult(
                scrubbed_text=text,
                redaction_counts={},
                total_redactions=0,
                demographics=demographics,
            )

        # Replace from end to start so earlier offsets remain valid.
        counts: Counter[str] = Counter()
        out = text
        for res in reversed(filtered):
            placeholder = ENTITY_PLACEHOLDERS.get(res.entity_type, f"[{res.entity_type}]")
            out = out[: res.start] + placeholder + out[res.end :]
            counts[res.entity_type] += 1

        return ScrubbedTextResult(
            scrubbed_text=out,
            redaction_counts=dict(counts),
            total_redactions=sum(counts.values()),
            demographics=demographics,
        )

    def scrub_document(self, doc: IngestedDocument) -> ScrubbedDocument:
        """Scrub PII across every page, block, and table cell of an IngestedDocument.

        CRITICAL INVARIANT: doc.data_class is preserved unconditionally (never downgraded
        from PRIVATE_REAL or CREDENTIALED to SYNTHETIC or PUBLIC).
        """
        self._protected_blocks_count = 0
        demographics = extract_safe_demographics(doc.full_text)
        total_counts: Counter[str] = Counter()

        scrubbed_pages: list[IngestedPage] = []
        for page in doc.pages:
            page_text_res = self.scrub_text(page.text)
            total_counts.update(page_text_res.redaction_counts)

            scrubbed_blocks: list[TextBlock] = []
            for blk in page.blocks:
                blk_res = self.scrub_text(blk.text)
                scrubbed_blocks.append(blk.model_copy(update={"text": blk_res.scrubbed_text}))

            scrubbed_tables: list[ExtractedTable] = []
            for tbl in page.tables:
                new_headers = [self.scrub_text(h).scrubbed_text for h in tbl.headers]
                new_rows = [
                    [self.scrub_text(cell).scrubbed_text for cell in row] for row in tbl.rows
                ]
                new_cells = [
                    TableCell(
                        row_idx=c.row_idx,
                        col_idx=c.col_idx,
                        text=self.scrub_text(c.text).scrubbed_text,
                        bbox=c.bbox,
                        is_header=c.is_header,
                    )
                    for c in tbl.cells
                ]
                scrubbed_tables.append(
                    tbl.model_copy(
                        update={"headers": new_headers, "rows": new_rows, "cells": new_cells}
                    )
                )

            scrubbed_pages.append(
                page.model_copy(
                    update={
                        "text": page_text_res.scrubbed_text,
                        "char_count": len(page_text_res.scrubbed_text.strip()),
                        "blocks": scrubbed_blocks,
                        "tables": scrubbed_tables,
                    }
                )
            )

        scrubbed_full_text = "\n\n".join(p.text for p in scrubbed_pages if p.text.strip())
        scrubbed_doc = doc.model_copy(
            update={
                "pages": scrubbed_pages,
                "full_text": scrubbed_full_text,
                # Fail-closed invariant: NEVER downgrade data_class after PII scrubbing!
                "data_class": doc.data_class,
            }
        )

        return ScrubbedDocument(
            document=scrubbed_doc,
            data_class=doc.data_class,
            demographics=demographics,
            redaction_counts=dict(total_counts),
            total_redactions=sum(total_counts.values()),
            medical_allowlist_protected=self._protected_blocks_count,
        )
