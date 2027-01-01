"""100-query concept-anchored local hybrid RAG benchmark (Milestone 3 / QG-3).

Evaluates 4 retrieval modes on Medibrief AI's local trusted medical KB (MedlinePlus Connect,
MedlinePlus Health Topics, NCI Dictionary of Cancer Terms, and CHV-aligned lexicon):
  1. `bm25`            — Local bm25s lexical baseline (unassisted raw query)
  2. `dense`           — Local CPU MedCPT dual-encoder + Qdrant Local baseline (raw query)
  3. `hybrid_rrf`      — Concept normalization + Exact LOINC + BM25 + MedCPT + RRF (k=60)
  4. `hybrid_reranked` — Full Medibrief AI stack (+ local CPU MedCPT-Cross-Encoder reranker)

Quality Gate QG-3 targets (TESTING_AND_EVALUATION.md §5):
  - Recall@3 >= 0.90
  - MRR      >= 0.85
  - `hybrid_reranked` outperforms single-mode baselines (`bm25` and `dense`)

Run via:
    uv run python -m eval.retrieval_bench
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from medibrief.kb.builder import load_kb_chunks
from medibrief.retrieve.embeddings import MedCPTEmbedder
from medibrief.retrieve.reranker import MedCPTReranker
from medibrief.retrieve.retriever import ConceptAnchoredHybridRetriever
from medibrief.retrieve.schemas import RetrievalMode


@dataclass(frozen=True)
class RetrievalBenchmarkQuery:
    """Single concept-anchored evaluation query with verified KB ground-truth doc_ids."""

    query_id: str
    category: str
    target_source: str
    query: str
    expected_doc_ids: tuple[str, ...]


# 100 realistic patient/clinical queries evenly distributed across 5 categories (20 each).
BENCHMARK_QUERIES_100: tuple[RetrievalBenchmarkQuery, ...] = (
    # ------------------------------------------------------------------
    # 1. US Standard Lab Panels (20 queries -> medlineplus_connect)
    # ------------------------------------------------------------------
    RetrievalBenchmarkQuery(
        "us_01",
        "us_lab",
        "medlineplus_connect",
        "What does my high ALT blood test mean?",
        ("medlineplus_connect:alt-blood-test", "medlineplus_connect:liver-function-tests"),
    ),
    RetrievalBenchmarkQuery(
        "us_02",
        "us_lab",
        "medlineplus_connect",
        "Explain AST enzyme result on liver panel",
        ("medlineplus_connect:ast-test", "medlineplus_connect:liver-function-tests"),
    ),
    RetrievalBenchmarkQuery(
        "us_03",
        "us_lab",
        "medlineplus_connect",
        "What does a high potassium blood test indicate?",
        ("medlineplus_connect:potassium-blood-test", "medlineplus_connect:electrolyte-panel"),
    ),
    RetrievalBenchmarkQuery(
        "us_04",
        "us_lab",
        "medlineplus_connect",
        "What does serum sodium level measure?",
        ("medlineplus_connect:sodium-blood-test", "medlineplus_connect:electrolyte-panel"),
    ),
    RetrievalBenchmarkQuery(
        "us_05",
        "us_lab",
        "medlineplus_connect",
        "What is a hemoglobin A1c test used for?",
        ("medlineplus_connect:hemoglobin-a1c-hba1c-test", "medlineplus_connect:a1c-test"),
    ),
    RetrievalBenchmarkQuery(
        "us_06",
        "us_lab",
        "medlineplus_connect",
        "Why is my TSH thyroid stimulating hormone low?",
        (
            "medlineplus_connect:tsh-thyroid-stimulating-hormone-test",
            "medlineplus_connect:thyroidtests-html",
        ),
    ),
    RetrievalBenchmarkQuery(
        "us_07",
        "us_lab",
        "medlineplus_connect",
        "What does a serum creatinine test show about kidney health?",
        ("medlineplus_connect:creatinine-test",),
    ),
    RetrievalBenchmarkQuery(
        "us_08",
        "us_lab",
        "medlineplus_connect",
        "What does estimated glomerular filtration rate eGFR mean?",
        (
            "medlineplus_connect:estimated-glomerular-filtration-rate-egfr-and-gfr-tests",
            "medlineplus_connect:kidneytests-html",
        ),
    ),
    RetrievalBenchmarkQuery(
        "us_09",
        "us_lab",
        "medlineplus_connect",
        "Explain blood urea nitrogen BUN lab result",
        ("medlineplus_connect:bun-blood-urea-nitrogen",),
    ),
    RetrievalBenchmarkQuery(
        "us_10",
        "us_lab",
        "medlineplus_connect",
        "What does low ferritin blood test mean?",
        ("medlineplus_connect:ferritin-blood-test",),
    ),
    RetrievalBenchmarkQuery(
        "us_11",
        "us_lab",
        "medlineplus_connect",
        "Explain elevated alkaline phosphatase blood test",
        ("medlineplus_connect:alkaline-phosphatase", "medlineplus_connect:liver-function-tests"),
    ),
    RetrievalBenchmarkQuery(
        "us_12",
        "us_lab",
        "medlineplus_connect",
        "What does gamma-glutamyl transferase GGT test check?",
        (
            "medlineplus_connect:gamma-glutamyl-transferase-ggt-test",
            "medlineplus_connect:liver-function-tests",
        ),
    ),
    RetrievalBenchmarkQuery(
        "us_13",
        "us_lab",
        "medlineplus_connect",
        "What is measured by a bilirubin blood test?",
        ("medlineplus_connect:bilirubin-blood-test",),
    ),
    RetrievalBenchmarkQuery(
        "us_14",
        "us_lab",
        "medlineplus_connect",
        "What does a high troponin blood test mean?",
        ("medlineplus_connect:troponin-test",),
    ),
    RetrievalBenchmarkQuery(
        "us_15",
        "us_lab",
        "medlineplus_connect",
        "Explain prothrombin time and INR clotting test",
        ("medlineplus_connect:prothrombin-time-test-and-inr-ptinr",),
    ),
    RetrievalBenchmarkQuery(
        "us_16",
        "us_lab",
        "medlineplus_connect",
        "What does C-reactive protein CRP blood test measure?",
        ("medlineplus_connect:c-reactive-protein-crp-test",),
    ),
    RetrievalBenchmarkQuery(
        "us_17",
        "us_lab",
        "medlineplus_connect",
        "What is erythrocyte sedimentation rate ESR test?",
        ("medlineplus_connect:erythrocyte-sedimentation-rate-esr",),
    ),
    RetrievalBenchmarkQuery(
        "us_18",
        "us_lab",
        "medlineplus_connect",
        "What does mean corpuscular volume MCV show on a CBC?",
        (
            "medlineplus_connect:mcv-mean-corpuscular-volume",
            "medlineplus_connect:red-blood-cell-rbc-indices",
        ),
    ),
    RetrievalBenchmarkQuery(
        "us_19",
        "us_lab",
        "medlineplus_connect",
        "Explain red cell distribution width RDW test result",
        ("medlineplus_connect:rdw-red-cell-distribution-width",),
    ),
    RetrievalBenchmarkQuery(
        "us_20",
        "us_lab",
        "medlineplus_connect",
        "What does a magnesium blood test evaluate?",
        ("medlineplus_connect:magnesium-blood-test",),
    ),
    # ------------------------------------------------------------------
    # 2. Indian Lab Aliases & Regional Terminology (20 queries)
    # ------------------------------------------------------------------
    RetrievalBenchmarkQuery(
        "in_01",
        "indian_alias",
        "medlineplus_connect",
        "What does high SGPT level mean on my lab report?",
        ("medlineplus_connect:alt-blood-test", "chv_open:alt-liver-enzyme"),
    ),
    RetrievalBenchmarkQuery(
        "in_02",
        "indian_alias",
        "medlineplus_connect",
        "Explain elevated SGOT enzyme test",
        ("medlineplus_connect:ast-test", "chv_open:ast-liver-enzyme"),
    ),
    RetrievalBenchmarkQuery(
        "in_03",
        "indian_alias",
        "medlineplus_connect",
        "What does Sr. Creatinine test measure?",
        ("medlineplus_connect:creatinine-test", "chv_open:creatinine-egfr-kidney"),
    ),
    RetrievalBenchmarkQuery(
        "in_04",
        "indian_alias",
        "medlineplus_connect",
        "Explain Total Leukocyte Count TLC on blood report",
        ("medlineplus_connect:white-blood-count-wbc", "chv_open:wbc-infection-cells"),
    ),
    RetrievalBenchmarkQuery(
        "in_05",
        "indian_alias",
        "medlineplus_connect",
        "What is Packed Cell Volume PCV in CBC?",
        ("medlineplus_connect:hematocrit-test",),
    ),
    RetrievalBenchmarkQuery(
        "in_06",
        "indian_alias",
        "medlineplus_connect",
        "What does FBS fasting blood sugar test check?",
        (
            "medlineplus_connect:blood-glucose-test",
            "medlineplus_connect:bloodglucose-html",
            "chv_open:fasting-blood-sugar",
        ),
    ),
    RetrievalBenchmarkQuery(
        "in_07",
        "indian_alias",
        "medlineplus_connect",
        "Explain PPBS postprandial blood sugar test",
        ("medlineplus_connect:blood-glucose-test", "chv_open:fasting-blood-sugar"),
    ),
    RetrievalBenchmarkQuery(
        "in_08",
        "indian_alias",
        "medlineplus_connect",
        "What does RBS random blood sugar measure?",
        ("medlineplus_connect:blood-glucose-test", "medlineplus_connect:bloodglucose-html"),
    ),
    RetrievalBenchmarkQuery(
        "in_09",
        "indian_alias",
        "medlineplus_connect",
        "What does low Haemoglobin Hb percentage mean?",
        ("medlineplus_connect:hemoglobin-test", "chv_open:hemoglobin-oxygen-protein"),
    ),
    RetrievalBenchmarkQuery(
        "in_10",
        "indian_alias",
        "medlineplus_connect",
        "Explain TGL lipid profile test result",
        ("medlineplus_connect:triglycerides-test", "chv_open:triglycerides-blood-fats"),
    ),
    RetrievalBenchmarkQuery(
        "in_11",
        "indian_alias",
        "medlineplus_connect",
        "What does SAP serum alkaline phosphatase test mean?",
        ("medlineplus_connect:alkaline-phosphatase",),
    ),
    RetrievalBenchmarkQuery(
        "in_12",
        "indian_alias",
        "medlineplus_connect",
        "Explain GGTP liver enzyme blood test",
        ("medlineplus_connect:gamma-glutamyl-transferase-ggt-test",),
    ),
    RetrievalBenchmarkQuery(
        "in_13",
        "indian_alias",
        "medlineplus_connect",
        "What does low Vit B12 cobalamin result mean?",
        ("medlineplus_connect:vitamin-b-test", "chv_open:vitamin-b12-nerve-vitamin"),
    ),
    RetrievalBenchmarkQuery(
        "in_14",
        "indian_alias",
        "medlineplus_connect",
        "What does 25-OH Vitamin D deficiency blood test show?",
        (
            "medlineplus_connect:vitamin-d-test",
            "medlineplus_connect:vitamind-html",
            "chv_open:vitamin-d-sunshine-vitamin",
        ),
    ),
    RetrievalBenchmarkQuery(
        "in_15",
        "indian_alias",
        "medlineplus_connect",
        "Explain Sr. Uric Acid report value",
        ("medlineplus_connect:uric-acid-test", "chv_open:uric-acid-gout"),
    ),
    RetrievalBenchmarkQuery(
        "in_16",
        "indian_alias",
        "medlineplus_connect",
        "What does FT4 free thyroxine test evaluate?",
        ("medlineplus_connect:thyroxine-t4-test", "medlineplus_connect:thyroidtests-html"),
    ),
    RetrievalBenchmarkQuery(
        "in_17",
        "indian_alias",
        "medlineplus_connect",
        "What does FT3 free triiodothyronine test measure?",
        ("medlineplus_connect:triiodothyronine-t3-tests", "medlineplus_connect:thyroidtests-html"),
    ),
    RetrievalBenchmarkQuery(
        "in_18",
        "indian_alias",
        "medlineplus_connect",
        "Explain S. Albumin liver protein blood test",
        ("medlineplus_connect:albumin-blood-test",),
    ),
    RetrievalBenchmarkQuery(
        "in_19",
        "indian_alias",
        "medlineplus_connect",
        "What does Sr. Calcium blood test check?",
        ("medlineplus_connect:calcium-blood-test", "medlineplus_connect:calcium-html"),
    ),
    RetrievalBenchmarkQuery(
        "in_20",
        "indian_alias",
        "medlineplus_connect",
        "Explain PT-INR coagulation test result",
        (
            "medlineplus_connect:prothrombin-time-test-and-inr-ptinr",
            "chv_open:inr-blood-clotting-time",
        ),
    ),
    # ------------------------------------------------------------------
    # 3. Lay Patient / Consumer Health Vocabulary Phrasing (20 queries)
    # ------------------------------------------------------------------
    RetrievalBenchmarkQuery(
        "chv_01",
        "lay_chv",
        "chv_lexicon",
        "What is the 3 month average blood sugar test?",
        (
            "chv_open:hba1c-3-month-sugar",
            "medlineplus_connect:hemoglobin-a1c-hba1c-test",
            "medlineplus_topic:6308",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_02",
        "lay_chv",
        "chv_lexicon",
        "What does bad cholesterol mean on my blood report?",
        (
            "chv_open:ldl-bad-cholesterol",
            "medlineplus_topic:6783",
            "medlineplus_connect:cholesterol-levels",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_03",
        "lay_chv",
        "chv_lexicon",
        "Why is good cholesterol called protective cholesterol?",
        (
            "chv_open:hdl-good-cholesterol",
            "medlineplus_topic:6785",
            "medlineplus_connect:cholesterol-levels",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_04",
        "lay_chv",
        "chv_lexicon",
        "What is the kidney waste filter blood test?",
        (
            "chv_open:creatinine-egfr-kidney",
            "medlineplus_connect:creatinine-test",
            "medlineplus_connect:estimated-glomerular-filtration-rate-egfr-and-gfr-tests",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_05",
        "lay_chv",
        "chv_lexicon",
        "What are blood clotting cells called on a blood count?",
        ("chv_open:platelets-clotting-cells", "medlineplus_connect:platelet-tests"),
    ),
    RetrievalBenchmarkQuery(
        "chv_06",
        "lay_chv",
        "chv_lexicon",
        "What are the infection fighting immune cells in blood?",
        ("chv_open:wbc-infection-cells", "medlineplus_connect:white-blood-count-wbc"),
    ),
    RetrievalBenchmarkQuery(
        "chv_07",
        "lay_chv",
        "chv_lexicon",
        "What is the yellow bile pigment blood test for jaundice?",
        (
            "chv_open:bilirubin-yellow-pigment",
            "medlineplus_connect:bilirubin-blood-test",
            "medlineplus_topic:4452",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_08",
        "lay_chv",
        "chv_lexicon",
        "What is the sunshine vitamin bone health blood test?",
        (
            "chv_open:vitamin-d-sunshine-vitamin",
            "medlineplus_connect:vitamin-d-test",
            "medlineplus_topic:5383",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_09",
        "lay_chv",
        "chv_lexicon",
        "What is the nerve vitamin blood test for red blood cells?",
        ("chv_open:vitamin-b12-nerve-vitamin", "medlineplus_connect:vitamin-b-test"),
    ),
    RetrievalBenchmarkQuery(
        "chv_10",
        "lay_chv",
        "chv_lexicon",
        "What blood test checks heart muscle injury during a heart attack?",
        ("chv_open:troponin-heart-muscle", "medlineplus_connect:troponin-test"),
    ),
    RetrievalBenchmarkQuery(
        "chv_11",
        "lay_chv",
        "chv_lexicon",
        "What is the warfarin blood thinner clotting time check?",
        (
            "chv_open:inr-blood-clotting-time",
            "medlineplus_connect:prothrombin-time-test-and-inr-ptinr",
            "medlineplus_topic:4861",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_12",
        "lay_chv",
        "chv_lexicon",
        "What does fatty liver fat buildup in liver mean?",
        ("chv_open:hepatic-steatosis-fatty-liver", "medlineplus_topic:6465"),
    ),
    RetrievalBenchmarkQuery(
        "chv_13",
        "lay_chv",
        "chv_lexicon",
        "What blood test checks stored body iron reserves?",
        ("chv_open:ferritin-iron-stores", "medlineplus_connect:ferritin-blood-test"),
    ),
    RetrievalBenchmarkQuery(
        "chv_14",
        "lay_chv",
        "chv_lexicon",
        "What is the gout joint crystal waste product blood test?",
        (
            "chv_open:uric-acid-gout",
            "medlineplus_connect:uric-acid-test",
            "medlineplus_topic:264",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_15",
        "lay_chv",
        "chv_lexicon",
        "What is the heart rhythm mineral salt electrolyte in blood?",
        (
            "chv_open:potassium-electrolyte",
            "medlineplus_connect:potassium-blood-test",
            "medlineplus_topic:5949",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_16",
        "lay_chv",
        "chv_lexicon",
        "What is the blood salt fluid balance electrolyte test?",
        (
            "chv_open:sodium-electrolyte",
            "medlineplus_connect:sodium-blood-test",
            "medlineplus_topic:3666",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_17",
        "lay_chv",
        "chv_lexicon",
        "What is the oxygen carrying iron protein in red blood cells?",
        (
            "chv_open:hemoglobin-oxygen-protein",
            "medlineplus_connect:hemoglobin-test",
            "nci:CDR45108",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_18",
        "lay_chv",
        "chv_lexicon",
        "What is the thyroid gland control hormone blood test?",
        (
            "chv_open:tsh-thyroid-control",
            "medlineplus_connect:tsh-thyroid-stimulating-hormone-test",
            "nci:CDR44559",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_19",
        "lay_chv",
        "chv_lexicon",
        "What are blood fats measured on a lipid panel?",
        (
            "chv_open:triglycerides-blood-fats",
            "medlineplus_connect:triglycerides-test",
            "medlineplus_topic:4277",
        ),
    ),
    RetrievalBenchmarkQuery(
        "chv_20",
        "lay_chv",
        "chv_lexicon",
        "What are body inflammation sed rate blood markers?",
        (
            "chv_open:crp-esr-inflammation",
            "medlineplus_connect:erythrocyte-sedimentation-rate-esr",
            "medlineplus_connect:c-reactive-protein-crp-test",
        ),
    ),
    # ------------------------------------------------------------------
    # 4. NCI Dictionary Pathology / Hematology / Oncology Terms (20)
    # ------------------------------------------------------------------
    RetrievalBenchmarkQuery(
        "nci_01",
        "nci_terminology",
        "nci_dictionary",
        "What is a biopsy?",
        ("nci:CDR45164", "medlineplus_topic:5921"),
    ),
    RetrievalBenchmarkQuery(
        "nci_02",
        "nci_terminology",
        "nci_dictionary",
        "What does benign mean on a pathology report?",
        ("nci:CDR45614",),
    ),
    RetrievalBenchmarkQuery(
        "nci_03",
        "nci_terminology",
        "nci_dictionary",
        "What does malignant mean in medical terminology?",
        ("nci:CDR45772",),
    ),
    RetrievalBenchmarkQuery(
        "nci_04",
        "nci_terminology",
        "nci_dictionary",
        "What is metastasis?",
        ("nci:CDR46710",),
    ),
    RetrievalBenchmarkQuery(
        "nci_05",
        "nci_terminology",
        "nci_dictionary",
        "What is carcinoma?",
        ("nci:CDR45963",),
    ),
    RetrievalBenchmarkQuery(
        "nci_06",
        "nci_terminology",
        "nci_dictionary",
        "What is neutropenia?",
        ("nci:CDR45361",),
    ),
    RetrievalBenchmarkQuery(
        "nci_07",
        "nci_terminology",
        "nci_dictionary",
        "What is thrombocytopenia?",
        ("nci:CDR45365", "medlineplus_topic:5218"),
    ),
    RetrievalBenchmarkQuery(
        "nci_08",
        "nci_terminology",
        "nci_dictionary",
        "What is a leukocyte?",
        ("nci:CDR46067", "nci:CDR45993"),
    ),
    RetrievalBenchmarkQuery(
        "nci_09",
        "nci_terminology",
        "nci_dictionary",
        "What is a biomarker?",
        ("nci:CDR45618",),
    ),
    RetrievalBenchmarkQuery(
        "nci_10",
        "nci_terminology",
        "nci_dictionary",
        "What is a tumor marker?",
        ("nci:CDR46636",),
    ),
    RetrievalBenchmarkQuery(
        "nci_11",
        "nci_terminology",
        "nci_dictionary",
        "What is a lymph node?",
        ("nci:CDR45762",),
    ),
    RetrievalBenchmarkQuery(
        "nci_12",
        "nci_terminology",
        "nci_dictionary",
        "What does nodule mean on a scan report?",
        ("nci:CDR44502",),
    ),
    RetrievalBenchmarkQuery(
        "nci_13",
        "nci_terminology",
        "nci_dictionary",
        "What does lesion mean in medical reports?",
        ("nci:CDR46324",),
    ),
    RetrievalBenchmarkQuery(
        "nci_14",
        "nci_terminology",
        "nci_dictionary",
        "What is a polyp?",
        ("nci:CDR45844",),
    ),
    RetrievalBenchmarkQuery(
        "nci_15",
        "nci_terminology",
        "nci_dictionary",
        "What is fibrosis?",
        ("nci:CDR45690",),
    ),
    RetrievalBenchmarkQuery(
        "nci_16",
        "nci_terminology",
        "nci_dictionary",
        "What is cytology?",
        ("nci:CDR335081",),
    ),
    RetrievalBenchmarkQuery(
        "nci_17",
        "nci_terminology",
        "nci_dictionary",
        "What is histology?",
        ("nci:CDR44171",),
    ),
    RetrievalBenchmarkQuery(
        "nci_18",
        "nci_terminology",
        "nci_dictionary",
        "What does prognosis mean?",
        ("nci:CDR45849",),
    ),
    RetrievalBenchmarkQuery(
        "nci_19",
        "nci_terminology",
        "nci_dictionary",
        "What does remission mean?",
        ("nci:CDR45867",),
    ),
    RetrievalBenchmarkQuery(
        "nci_20",
        "nci_terminology",
        "nci_dictionary",
        "What is neuropathy?",
        ("nci:CDR46041", "medlineplus_topic:1465"),
    ),
    # ------------------------------------------------------------------
    # 5. MedlinePlus Health Topics & Clinical Conditions (20 queries)
    # ------------------------------------------------------------------
    RetrievalBenchmarkQuery(
        "cond_01",
        "clinical_condition",
        "medlineplus_topic",
        "What is hypothyroidism underactive thyroid?",
        ("medlineplus_topic:6175", "nci:CDR44547"),
    ),
    RetrievalBenchmarkQuery(
        "cond_02",
        "clinical_condition",
        "medlineplus_topic",
        "What is hyperthyroidism overactive thyroid?",
        ("medlineplus_topic:6177", "nci:CDR45717"),
    ),
    RetrievalBenchmarkQuery(
        "cond_03",
        "clinical_condition",
        "medlineplus_topic",
        "What is chronic kidney disease?",
        ("medlineplus_topic:5987", "medlineplus_topic:91"),
    ),
    RetrievalBenchmarkQuery(
        "cond_04",
        "clinical_condition",
        "medlineplus_topic",
        "What is prediabetes?",
        ("medlineplus_topic:5784",),
    ),
    RetrievalBenchmarkQuery(
        "cond_05",
        "clinical_condition",
        "medlineplus_topic",
        "What is cirrhosis of the liver?",
        ("medlineplus_topic:190", "nci:CDR45478"),
    ),
    RetrievalBenchmarkQuery(
        "cond_06",
        "clinical_condition",
        "medlineplus_topic",
        "What is jaundice yellowing of skin and eyes?",
        ("medlineplus_topic:4452", "nci:CDR46328"),
    ),
    RetrievalBenchmarkQuery(
        "cond_07",
        "clinical_condition",
        "medlineplus_topic",
        "What is gout joint inflammation?",
        ("medlineplus_topic:264",),
    ),
    RetrievalBenchmarkQuery(
        "cond_08",
        "clinical_condition",
        "medlineplus_topic",
        "What is Hodgkin lymphoma?",
        ("medlineplus_topic:1262", "nci:CDR270800"),
    ),
    RetrievalBenchmarkQuery(
        "cond_09",
        "clinical_condition",
        "medlineplus_topic",
        "What is Crohn's disease?",
        ("medlineplus_topic:119",),
    ),
    RetrievalBenchmarkQuery(
        "cond_10",
        "clinical_condition",
        "medlineplus_topic",
        "What are gallstones?",
        ("medlineplus_topic:4643",),
    ),
    RetrievalBenchmarkQuery(
        "cond_11",
        "clinical_condition",
        "medlineplus_topic",
        "What is pancreatitis?",
        ("medlineplus_topic:5876",),
    ),
    RetrievalBenchmarkQuery(
        "cond_12",
        "clinical_condition",
        "medlineplus_topic",
        "What is metabolic syndrome?",
        ("medlineplus_topic:3528",),
    ),
    RetrievalBenchmarkQuery(
        "cond_13",
        "clinical_condition",
        "medlineplus_topic",
        "What is hemochromatosis iron overload?",
        ("medlineplus_topic:1220",),
    ),
    RetrievalBenchmarkQuery(
        "cond_14",
        "clinical_condition",
        "medlineplus_topic",
        "What is thalassemia?",
        ("medlineplus_topic:4239",),
    ),
    RetrievalBenchmarkQuery(
        "cond_15",
        "clinical_condition",
        "medlineplus_topic",
        "What is sickle cell disease?",
        ("medlineplus_topic:402",),
    ),
    RetrievalBenchmarkQuery(
        "cond_16",
        "clinical_condition",
        "medlineplus_topic",
        "What is hypoglycemia low blood sugar?",
        ("medlineplus_topic:1264", "nci:CDR44114"),
    ),
    RetrievalBenchmarkQuery(
        "cond_17",
        "clinical_condition",
        "medlineplus_topic",
        "What is hyperglycemia high blood sugar?",
        ("medlineplus_topic:6125", "nci:CDR44208"),
    ),
    RetrievalBenchmarkQuery(
        "cond_18",
        "clinical_condition",
        "medlineplus_topic",
        "What is steatotic liver disease?",
        ("medlineplus_topic:6465", "chv_open:hepatic-steatosis-fatty-liver"),
    ),
    RetrievalBenchmarkQuery(
        "cond_19",
        "clinical_condition",
        "medlineplus_topic",
        "What is aplastic anemia?",
        ("medlineplus_topic:5955", "medlineplus_topic:139"),
    ),
    RetrievalBenchmarkQuery(
        "cond_20",
        "clinical_condition",
        "medlineplus_topic",
        "What is folic acid vitamin B9?",
        ("medlineplus_topic:1611", "medlineplus_connect:vitamin-b-test"),
    ),
)


def _compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"count": 0, "recall_at_1": 0.0, "recall_at_3": 0.0, "recall_at_5": 0.0, "mrr": 0.0}
    r1 = sum(1 for r in records if r["hit_at_1"]) / n
    r3 = sum(1 for r in records if r["hit_at_3"]) / n
    r5 = sum(1 for r in records if r["hit_at_5"]) / n
    mrr = sum(r["reciprocal_rank"] for r in records) / n
    mean_lat = sum(r["latency_ms"] for r in records) / n
    return {
        "count": n,
        "recall_at_1": round(r1, 4),
        "recall_at_3": round(r3, 4),
        "recall_at_5": round(r5, 4),
        "mrr": round(mrr, 4),
        "mean_latency_ms": round(mean_lat, 1),
    }


def run_benchmark(
    *,
    kb_dir: Path = Path("./data/kb"),
    qdrant_dir: Path = Path("./data/qdrant"),
    bm25_dir: Path = Path("./data/bm25"),
    models_dir: Path = Path("./data/models"),
    out_json: Path = Path("./eval/results/m3_retrieval_benchmark.json"),
    reindex: bool = True,
) -> dict[str, Any]:
    """Index local KB into Qdrant + bm25s and execute the 100-query 4-mode benchmark."""
    chunks_path = kb_dir / "chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"KB chunks not found at {chunks_path}. "
            "Run `uv run python -m medibrief.kb.builder` first."
        )

    chunks = load_kb_chunks(chunks_path)
    present_doc_ids = {c.doc_id for c in chunks}
    missing_targets = [
        (q.query_id, doc_id)
        for q in BENCHMARK_QUERIES_100
        for doc_id in q.expected_doc_ids
        if doc_id not in present_doc_ids
    ]
    if missing_targets:
        raise ValueError(f"Benchmark ground truth references missing KB doc_ids: {missing_targets}")

    embedder = MedCPTEmbedder(models_dir=models_dir)
    reranker = MedCPTReranker(models_dir=models_dir)
    retriever = ConceptAnchoredHybridRetriever(
        qdrant_path=qdrant_dir,
        bm25_path=bm25_dir,
        models_dir=models_dir,
        embedder=embedder,
        reranker=reranker,
    )

    t_idx0 = time.perf_counter()
    if reindex:
        indexed_count = retriever.index_chunks(chunks, recreate=True)
        embedder.release_article_encoder()
    else:
        retriever.load_persisted_bm25()
        indexed_count = len(chunks)
    index_seconds = round(time.perf_counter() - t_idx0, 2)

    # Warm up local CPU MedCPT query & cross-encoder weights before timing steady-state latency.
    t_warm0 = time.perf_counter()
    embedder.encode_query("warmup medical query")
    if chunks:
        reranker.score_pairs("warmup medical query", [chunks[0]])
    warmup_seconds = round(time.perf_counter() - t_warm0, 2)

    modes = (
        RetrievalMode.BM25,
        RetrievalMode.DENSE,
        RetrievalMode.HYBRID_RRF,
        RetrievalMode.HYBRID_RERANKED,
    )
    results_by_mode: dict[str, Any] = {}

    try:
        for mode in modes:
            per_query: list[dict[str, Any]] = []
            by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
            by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)

            for bq in BENCHMARK_QUERIES_100:
                bundle = retriever.retrieve_concept(
                    bq.query,
                    loinc_code=None,
                    mode=mode,
                    selective_rerank=False,
                    top_k=5,
                    max_tokens=2000,
                )
                returned_doc_ids: list[str] = []
                for p in bundle.passages:
                    if p.doc_id not in returned_doc_ids:
                        returned_doc_ids.append(p.doc_id)

                expected_set = set(bq.expected_doc_ids)
                first_hit_rank: int | None = None
                for rank_idx, doc_id in enumerate(returned_doc_ids, start=1):
                    if doc_id in expected_set:
                        first_hit_rank = rank_idx
                        break

                rec = {
                    "query_id": bq.query_id,
                    "category": bq.category,
                    "target_source": bq.target_source,
                    "query": bq.query,
                    "expected_doc_ids": list(bq.expected_doc_ids),
                    "top_doc_ids": returned_doc_ids[:5],
                    "first_hit_rank": first_hit_rank,
                    "hit_at_1": first_hit_rank == 1,
                    "hit_at_3": first_hit_rank is not None and first_hit_rank <= 3,
                    "hit_at_5": first_hit_rank is not None and first_hit_rank <= 5,
                    "reciprocal_rank": round(1.0 / first_hit_rank, 4) if first_hit_rank else 0.0,
                    "status": bundle.status.value,
                    "latency_ms": bundle.latency_ms,
                }
                per_query.append(rec)
                by_category[bq.category].append(rec)
                by_source[bq.target_source].append(rec)

            misses = [r for r in per_query if not r["hit_at_3"]]
            results_by_mode[mode.value] = {
                "overall": _compute_metrics(per_query),
                "by_category": {k: _compute_metrics(v) for k, v in sorted(by_category.items())},
                "by_target_source": {k: _compute_metrics(v) for k, v in sorted(by_source.items())},
                "misses_at_3": misses,
            }
    finally:
        retriever.close()

    hr = results_by_mode["hybrid_reranked"]["overall"]
    bm = results_by_mode["bm25"]["overall"]
    dn = results_by_mode["dense"]["overall"]

    qg3_passed = (
        hr["recall_at_3"] >= 0.90
        and hr["mrr"] >= 0.85
        and hr["recall_at_3"] >= max(bm["recall_at_3"], dn["recall_at_3"])
        and hr["mrr"] >= max(bm["mrr"], dn["mrr"])
    )

    report = {
        "benchmark_name": "Medibrief AI Milestone 3 — 100-Query Concept-Anchored Retrieval",
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "total_queries": len(BENCHMARK_QUERIES_100),
        "indexed_chunks": indexed_count,
        "index_build_seconds": index_seconds,
        "model_warmup_seconds": warmup_seconds,
        "models": {
            "article_encoder": "ncbi/MedCPT-Article-Encoder",
            "query_encoder": "ncbi/MedCPT-Query-Encoder",
            "cross_encoder": "ncbi/MedCPT-Cross-Encoder",
            "sparse_index": "bm25s",
            "vector_store": "qdrant-client (local mode)",
        },
        "qg3_thresholds": {
            "recall_at_3_min": 0.90,
            "mrr_min": 0.85,
            "beats_single_mode_baselines": True,
        },
        "qg3_passed": qg3_passed,
        "modes": results_by_mode,
        "queries": [asdict(q) for q in BENCHMARK_QUERIES_100],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Medibrief AI's 100-query Milestone 3 local hybrid RAG benchmark."
    )
    parser.add_argument("--kb-dir", type=Path, default=Path("./data/kb"))
    parser.add_argument("--qdrant-dir", type=Path, default=Path("./data/qdrant"))
    parser.add_argument("--bm25-dir", type=Path, default=Path("./data/bm25"))
    parser.add_argument("--models-dir", type=Path, default=Path("./data/models"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./eval/results/m3_retrieval_benchmark.json"),
    )
    parser.add_argument("--no-reindex", action="store_true")
    args = parser.parse_args(argv)

    report = run_benchmark(
        kb_dir=args.kb_dir,
        qdrant_dir=args.qdrant_dir,
        bm25_dir=args.bm25_dir,
        models_dir=args.models_dir,
        out_json=args.out,
        reindex=not args.no_reindex,
    )

    print(
        f"Benchmark complete ({report['total_queries']} queries, "
        f"{report['indexed_chunks']} chunks)"
    )
    print(f"Index build: {report['index_build_seconds']}s | QG-3 Passed: {report['qg3_passed']}")
    for mode_name, mode_data in report["modes"].items():
        ov = mode_data["overall"]
        print(
            f"  {mode_name:16s} | R@1={ov['recall_at_1']:.4f} | R@3={ov['recall_at_3']:.4f} "
            f"| R@5={ov['recall_at_5']:.4f} | MRR={ov['mrr']:.4f} | {ov['mean_latency_ms']} ms"
        )
    print(f"Saved report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
