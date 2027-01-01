"""Consumer Health Vocabulary (CHV) local ingestor bridging lay patient terms to clinical concepts.

Licensing & Redistribution Compliance (LICENSES.md, ASM-004):
- Raw UMLS Metathesaurus / official CHV distribution files require a free UMLS license and
  are NEVER committed or redistributed in Git.
- When a user provides a local registered CHV flatfile (`CHV_concepts_terms_flatfile_*.tsv`)
  or UMLS `MRCONSO.RRF`, `load_official_chv_file()` ingests it locally under `source_id="umls-chv"`.
- In environments without a registered UMLS flatfile, `build_open_chv_aligned_documents()`
  builds a transparently attributed open consumer-to-clinical synonym lexicon
  (`source_id="medibrief-chv-open"`) so lay patient queries resolve cleanly.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from medibrief.kb.schemas import KBDocument, SourceType

UMLS_CHV_PUBLISHER = "Open Access & Collaborative Consumer Health Vocabulary (UMLS CHV)"
UMLS_CHV_URL = "https://www.nlm.nih.gov/research/umls/sourcereleasedocs/current/CHV/"
UMLS_CHV_LICENSE = (
    "UMLS Metathesaurus / CHV Licence (registered local copy; raw source not redistributed)."
)

OPEN_CHV_PUBLISHER = "Medibrief AI Open Consumer-Clinical Synonym Lexicon (CHV-Aligned)"
OPEN_CHV_LICENSE = (
    "Medibrief AI open consumer-health lay-term mapping aligned with CHV/LOINC concepts "
    "(no raw UMLS/CHV flatfile redistributed; educational use only)."
)

# Open CHV-aligned consumer lay phrasing <-> clinical concept entries.
# Each tuple: (slug, clinical_title, loinc_codes, umls_cuis, lay_synonyms, plain_bridge_text)
_OPEN_CHV_MAPPINGS: tuple[
    tuple[str, str, list[str], list[str], list[str], str], ...
] = (
    (
        "alt-liver-enzyme",
        "ALT / SGPT (Liver Enzyme Test)",
        ["1742-6"],
        ["C0001899"],
        [
            "high liver enzyme",
            "liver enzyme blood test",
            "SGPT test",
            "ALT liver test",
            "liver injury enzyme",
            "alanine transaminase",
        ],
        "Consumer health terms for Alanine Aminotransferase (ALT, also called SGPT): "
        "commonly described by patients as a liver enzyme test or liver damage marker. "
        "ALT is an enzyme found mainly in liver cells and is measured as part of a liver "
        "function test (LFT) panel.",
    ),
    (
        "ast-liver-enzyme",
        "AST / SGOT (Liver & Muscle Enzyme Test)",
        ["1920-8"],
        ["C0004002"],
        [
            "SGOT test",
            "AST liver test",
            "aspartate transaminase",
            "liver and heart enzyme",
        ],
        "Consumer health terms for Aspartate Aminotransferase (AST, also called SGOT): "
        "an enzyme found in the liver, heart, and muscles. Often reviewed alongside ALT/SGPT "
        "in a liver function test (LFT) panel.",
    ),
    (
        "hba1c-3-month-sugar",
        "HbA1c (3-Month Average Blood Sugar Test)",
        ["4548-4"],
        ["C0019017"],
        [
            "3 month blood sugar average",
            "three month sugar test",
            "long term blood sugar",
            "diabetes average sugar test",
            "A1C test",
            "glycated hemoglobin",
        ],
        "Consumer health terms for Hemoglobin A1c (HbA1c): patients commonly refer to HbA1c "
        "as the 3-month average blood sugar test or diabetes sugar test. It reflects average "
        "blood glucose attached to red blood cell hemoglobin over roughly 2 to 3 months.",
    ),
    (
        "fasting-blood-sugar",
        "Fasting Blood Sugar / Glucose (FBS)",
        ["1558-6", "2345-7"],
        ["C0005802"],
        [
            "fasting sugar test",
            "empty stomach blood sugar",
            "blood sugar level",
            "FBS",
            "PPBS",
            "post meal sugar",
            "RBS",
            "low blood sugar",
            "high blood sugar",
        ],
        "Consumer health terms for Blood Glucose (Fasting Blood Sugar / FBS, Postprandial "
        "Blood Sugar / PPBS, Random Blood Sugar / RBS): measures the amount of sugar in the "
        "bloodstream before or after eating.",
    ),
    (
        "potassium-electrolyte",
        "Potassium (Heart & Muscle Rhythm Electrolyte)",
        ["2823-3"],
        ["C0032821"],
        [
            "high potassium",
            "low potassium",
            "heart rhythm electrolyte",
            "blood potassium salt",
            "K+ blood test",
            "hyperkalemia",
        ],
        "Consumer health terms for Serum Potassium (K+): an essential blood electrolyte and "
        "mineral salt that helps nerves, muscles, and the heart rhythm function normally. "
        "Very high or very low potassium levels require prompt medical evaluation.",
    ),
    (
        "sodium-electrolyte",
        "Sodium (Fluid Balance Electrolyte)",
        ["2951-2"],
        ["C0037473"],
        [
            "blood salt level",
            "low sodium",
            "high sodium",
            "fluid balance salt",
            "Na+ blood test",
            "hyponatremia",
        ],
        "Consumer health terms for Serum Sodium (Na+): commonly called blood salt level, "
        "sodium is a key electrolyte regulating fluid balance, nerve signaling, "
        "and blood pressure.",
    ),
    (
        "hemoglobin-oxygen-protein",
        "Hemoglobin / Hb (Oxygen-Carrying Red Blood Cell Protein)",
        ["718-7"],
        ["C0019046"],
        [
            "low blood count",
            "oxygen carrying protein",
            "red blood cell protein",
            "blood iron protein",
            "low hemoglobin anemia",
            "Hb percentage",
        ],
        "Consumer health terms for Hemoglobin (Hb / Haemoglobin): the iron-rich protein "
        "inside red blood cells that carries oxygen from the lungs to tissues. Low hemoglobin "
        "is commonly discussed in relation to anemia.",
    ),
    (
        "creatinine-egfr-kidney",
        "Creatinine & eGFR (Kidney Waste Filter Tests)",
        ["2160-0", "33914-3"],
        ["C0010294"],
        [
            "kidney waste filter test",
            "kidney function blood test",
            "Sr Creatinine",
            "kidney clearance rate",
            "KFT kidney test",
            "waste product in blood",
        ],
        "Consumer health terms for Serum Creatinine (Sr. Creatinine) and eGFR: commonly "
        "described as kidney waste filter tests. Creatinine is a muscle waste product filtered "
        "out by the kidneys, and eGFR estimates how well the kidneys filter blood.",
    ),
    (
        "tsh-thyroid-control",
        "TSH (Thyroid Gland Control Hormone)",
        ["3016-3"],
        ["C0040160"],
        [
            "thyroid control hormone",
            "thyroid gland test",
            "overactive thyroid test",
            "underactive thyroid test",
            "thyroid blood check",
        ],
        "Consumer health terms for Thyroid Stimulating Hormone (TSH): made by the pituitary "
        "gland to tell the thyroid how much thyroid hormone to produce. Commonly checked for "
        "underactive thyroid (hypothyroidism) or overactive thyroid (hyperthyroidism).",
    ),
    (
        "ldl-bad-cholesterol",
        "LDL Cholesterol ('Bad' Cholesterol)",
        ["2089-1"],
        ["C0023824"],
        [
            "bad cholesterol",
            "artery clogging cholesterol",
            "LDL-C",
            "low density fat",
        ],
        "Consumer health terms for LDL Cholesterol: widely known as 'bad' cholesterol because "
        "high levels can contribute to plaque buildup inside blood vessel walls over time.",
    ),
    (
        "hdl-good-cholesterol",
        "HDL Cholesterol ('Good' Cholesterol)",
        ["2085-9"],
        ["C0023820"],
        [
            "good cholesterol",
            "protective cholesterol",
            "HDL-C",
            "heart healthy cholesterol",
        ],
        "Consumer health terms for HDL Cholesterol: widely known as 'good' cholesterol "
        "because it helps carry excess cholesterol back to the liver for removal.",
    ),
    (
        "triglycerides-blood-fats",
        "Triglycerides (Blood Fats)",
        ["2571-8"],
        ["C0041010"],
        [
            "blood fats",
            "fat in blood",
            "TGL",
            "lipid panel fats",
        ],
        "Consumer health terms for Triglycerides (TG / TGL): the most common type of fat "
        "circulating in the blood, measured as part of a lipid profile.",
    ),
    (
        "bilirubin-yellow-pigment",
        "Total & Direct Bilirubin (Yellow Bile Pigment / Jaundice Test)",
        ["1975-2", "1968-7"],
        ["C0005437"],
        [
            "yellow pigment liver test",
            "jaundice blood test",
            "yellow skin pigment",
            "bile pigment test",
            "Gilbert syndrome pigment",
        ],
        "Consumer health terms for Bilirubin: a yellowish pigment produced when old red blood "
        "cells break down and processed by the liver. Elevated bilirubin is associated with "
        "jaundice or benign conditions such as Gilbert syndrome.",
    ),
    (
        "platelets-clotting-cells",
        "Platelets / PLT (Blood Clotting Cells)",
        ["777-3"],
        ["C0005821"],
        [
            "clotting cells",
            "blood clotting cells",
            "low platelets bleeding",
            "platelet count",
            "thrombocytes",
        ],
        "Consumer health terms for Platelets (PLT): tiny blood cell fragments that stick "
        "together to form clots and stop bleeding. Measured on a Complete Blood Count (CBC).",
    ),
    (
        "wbc-infection-cells",
        "WBC / TLC (Infection-Fighting White Blood Cells)",
        ["6690-2"],
        ["C0023516"],
        [
            "infection fighting cells",
            "white blood cell count",
            "TLC",
            "immune cells in blood",
            "high white count infection",
        ],
        "Consumer health terms for White Blood Cell Count (WBC / Total Leukocyte Count / TLC): "
        "immune system cells in the blood that help fight infections and respond to inflammation.",
    ),
    (
        "vitamin-b12-nerve-vitamin",
        "Vitamin B12 (Nerve & Red Blood Cell Vitamin)",
        ["2132-9"],
        ["C0042845"],
        [
            "nerve vitamin",
            "energy vitamin blood test",
            "B12 deficiency",
            "cobalamin",
            "Vit B12",
        ],
        "Consumer health terms for Vitamin B12 (Cobalamin): an essential nutrient needed to "
        "make healthy red blood cells and keep nerves functioning properly.",
    ),
    (
        "vitamin-d-sunshine-vitamin",
        "Vitamin D (Sunshine / Bone Health Vitamin)",
        ["1989-3"],
        ["C0042866"],
        [
            "sunshine vitamin",
            "bone vitamin blood test",
            "25-OH Vitamin D",
            "low vitamin D",
        ],
        "Consumer health terms for 25-Hydroxy Vitamin D: commonly called the sunshine vitamin, "
        "it helps the body absorb calcium and maintain strong bones and muscle function.",
    ),
    (
        "troponin-heart-muscle",
        "Troponin I (Heart Muscle Injury Blood Test)",
        ["10839-9"],
        ["C0041199"],
        [
            "heart attack blood test",
            "heart muscle injury marker",
            "cardiac enzyme test",
            "chest pain blood test",
        ],
        "Consumer health terms for Cardiac Troponin I: a protein released into the bloodstream "
        "when heart muscle cells are injured. Used urgently when evaluating suspected "
        "heart injury.",
    ),
    (
        "inr-blood-clotting-time",
        "INR / Prothrombin Time (Blood Thinner Clotting Test)",
        ["6301-6"],
        ["C0525032"],
        [
            "blood thinner test",
            "clotting time test",
            "warfarin blood check",
            "PT INR",
        ],
        "Consumer health terms for INR (International Normalized Ratio / Prothrombin Time): "
        "measures how quickly blood clots and is often used to monitor blood-thinning medicines.",
    ),
    (
        "hepatic-steatosis-fatty-liver",
        "Hepatic Steatosis (Fatty Liver)",
        [],
        ["C0015695"],
        [
            "fatty liver",
            "fat buildup in liver",
            "liver fat",
            "early hepatic steatosis",
            "MASLD",
            "NAFLD",
        ],
        "Consumer health terms for Hepatic Steatosis: commonly known as fatty liver, meaning "
        "excess fat accumulation inside liver cells. When a report says 'cannot exclude early "
        "hepatic steatosis', it indicates a possibility rather than a confirmed diagnosis.",
    ),
    (
        "crp-esr-inflammation",
        "CRP & ESR (Body Inflammation Blood Markers)",
        ["1988-5", "4537-7"],
        ["C0006560"],
        [
            "inflammation blood test",
            "swelling marker in blood",
            "sed rate",
            "C-reactive protein",
        ],
        "Consumer health terms for C-Reactive Protein (CRP) and Erythrocyte Sedimentation Rate "
        "(ESR / sed rate): non-specific blood markers that rise when inflammation is present.",
    ),
    (
        "ferritin-iron-stores",
        "Ferritin (Stored Body Iron Test)",
        ["2276-4"],
        ["C0015855"],
        [
            "iron stores test",
            "stored iron level",
            "low iron test",
            "iron deficiency marker",
        ],
        "Consumer health terms for Serum Ferritin: a blood protein that stores iron; a low "
        "ferritin level reflects depleted body iron reserves.",
    ),
    (
        "uric-acid-gout",
        "Uric Acid (Gout & Joint Crystal Test)",
        ["3084-1"],
        ["C0041980"],
        [
            "gout blood test",
            "high uric acid",
            "joint crystal waste product",
        ],
        "Consumer health terms for Serum Uric Acid: a waste product formed when the body "
        "breaks down purines; high levels can be associated with gout or kidney stones.",
    ),
)


def build_open_chv_aligned_documents(*, ingested_at_utc: str | None = None) -> list[KBDocument]:
    """Build honestly attributed CHV-aligned consumer-to-clinical synonym documents."""
    now_utc = ingested_at_utc or datetime.now(UTC).isoformat()
    docs: list[KBDocument] = []
    for slug, title, loincs, cuis, synonyms, text in _OPEN_CHV_MAPPINGS:
        syn_line = f"Lay / patient synonyms: {', '.join(synonyms)}."
        docs.append(
            KBDocument(
                doc_id=f"chv_open:{slug}",
                source_id="medibrief-chv-open",
                source_type=SourceType.CHV_LEXICON,
                title=title,
                publisher=OPEN_CHV_PUBLISHER,
                source_url=UMLS_CHV_URL,
                published_or_updated_date=now_utc[:10],
                license_notice=OPEN_CHV_LICENSE,
                content_text=f"{text}\n{syn_line}",
                loinc_codes=list(loincs),
                umls_cuis=list(cuis),
                aliases=list(dict.fromkeys([title, *synonyms])),
                category="lay_synonym",
                ingested_at_utc=now_utc,
            )
        )
    return docs


def load_official_chv_flatfile(
    path: Path,
    *,
    max_concepts: int = 500,
    ingested_at_utc: str | None = None,
) -> list[KBDocument]:
    """Ingest a user-supplied official CHV TSV flatfile (never redistributed in Git).

    Expected tab-separated columns (standard OAC CHV flatfile):
      CUI | term | chv_preferred_name | umls_preferred_name | ...
    """
    now_utc = ingested_at_utc or datetime.now(UTC).isoformat()
    grouped_terms: dict[str, list[str]] = defaultdict(list)
    preferred_title: dict[str, str] = {}

    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) < 3:
                continue
            cui = row[0].strip()
            if not cui or cui.upper() == "CUI":
                continue
            term = row[1].strip()
            chv_pref = row[2].strip()
            umls_pref = row[3].strip() if len(row) > 3 else ""
            if cui not in preferred_title:
                preferred_title[cui] = umls_pref or chv_pref or term
            for candidate in (term, chv_pref, umls_pref):
                if candidate and candidate not in grouped_terms[cui]:
                    grouped_terms[cui].append(candidate)

    docs: list[KBDocument] = []
    for cui, terms in list(grouped_terms.items())[:max_concepts]:
        title = preferred_title[cui]
        body = (
            f"Consumer Health Vocabulary (UMLS CUI {cui}) for '{title}'. "
            f"Consumer and clinical synonyms: {', '.join(terms[:20])}."
        )
        docs.append(
            KBDocument(
                doc_id=f"chv_umls:{cui}",
                source_id="umls-chv",
                source_type=SourceType.CHV_LEXICON,
                title=title,
                publisher=UMLS_CHV_PUBLISHER,
                source_url=UMLS_CHV_URL,
                published_or_updated_date=None,
                license_notice=UMLS_CHV_LICENSE,
                content_text=body,
                umls_cuis=[cui],
                aliases=terms[:25],
                category="lay_synonym",
                ingested_at_utc=now_utc,
            )
        )
    return docs
