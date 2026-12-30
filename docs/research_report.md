# Medical Report Summarization for Patients Using LLMs and RAG

**Research Report** · Version 1.0 · December 2026
**Status:** Research and planning only. No implementation has started and no experiments have been run.

---

### How to read this report

This report separates **what existing research has shown** from **what we propose**:

| Marker | Meaning |
|---|---|
| **[Existing]** | A finding from published research or documentation. |
| **[Existing, to verify]** | A finding seen in secondary sources during our literature search. It must be checked against the original paper before we cite it formally. |
| **[Proposed]** | Our own idea, design choice or hypothesis. It has **not** been tested yet. |

> [!NOTE]
> This report contains **no experimental results**. All numbers attributed to other work come from the cited studies. Any targets or estimates for our system are labelled as proposals or assumptions.

---

## 1. Project Overview

| Item | Description |
|---|---|
| **Title** | Medical Report Summarization for Patients Using LLMs and RAG |
| **Goal** | Turn complex medical reports into accurate, simple explanations that patients can understand |
| **Inputs** | Blood/lab test reports, radiology reports, pathology reports, discharge summaries, clinical notes (PDF, scanned image or text) |
| **Output** | A short, layered, plain-language explanation with a glossary, questions to ask the doctor, and links back to the original report |
| **Core technologies** | Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), OCR, medical terminology linking, automatic fact verification |
| **Intended use** | **Patient education only.** The system explains what the report says. It does not diagnose, predict outcomes or recommend treatment. |
| **Deliverables** | (1) A working research prototype, (2) an evaluation benchmark, (3) an academic research paper |

---

## 2. Problem Statement

Patients increasingly get direct access to their medical reports through patient portals and diagnostic labs. These reports are written **by clinicians for clinicians**. They contain:

- **Medical terminology:** "hepatic steatosis", "lymphadenopathy"
- **Abbreviations:** "SOB", "HbA1c", "eGFR", "NAD"
- **Numeric test values** with units and reference ranges
- **Hedged clinical language:** "cannot be excluded", "likely represents", "clinical correlation advised"

As a result, patients often misunderstand their results, become anxious, or miss important information such as a follow-up recommendation.

**Why simply asking a chatbot is not enough:** general LLMs produce fluent, readable text, but published studies show they can **leave out important findings, add facts that are not in the report, misjudge whether a lab value is high or low, and change how certain a finding is** (see Section 3). In a patient-facing tool, each of these errors can cause harm.

**Problem to solve:** build a system that produces explanations that are **easy to read** *and* **faithful, complete and safe**, using trusted medical knowledge rather than the LLM's memory alone.

---

## 3. Research Background and Existing Approaches

### 3.1 How the field has approached the problem

| Approach | How it works | Strengths | Weaknesses |
|---|---|---|---|
| **Dictionary / glossary linking** (e.g., NoteAid) | Detects medical terms and shows lay definitions | Predictable, low risk | Does not explain the overall meaning of the report |
| **Fine-tuned sequence-to-sequence models** (e.g., T5, BART) | Trained on pairs of expert text and simplified text | Small and efficient | Needs paired training data, which is scarce |
| **Prompted LLMs** (GPT-4 class, Llama, Gemma, etc.) | Instruction prompt such as "explain this report simply" | Very fluent; needs no training data | Omissions, hallucinations, numeric errors |
| **LLM + RAG** | Retrieves reference text and gives it to the LLM | Grounds explanations in trusted sources | Retrieval can be noisy or off-topic |
| **Human-in-the-loop** | A clinician reviews AI drafts before release | Safest | Costly and slow; does not scale to direct patient use |

### 3.2 Key findings from existing research

**Readability improves, but safety issues remain**
- **[Existing]** Zaretsky et al. (2024) used GPT-4 to rewrite 50 hospital discharge summaries for patients:
  - Reading grade level fell from 11.0 to 6.2.
  - PEMAT understandability rose from 13% to 81%.
  - Physician reviewers raised **safety concerns in 18% of reviews, mainly because of omissions**.
- **[Existing]** Jeblick et al. (2024) found that ChatGPT-simplified radiology reports were generally rated as accurate and helpful by radiologists. Some outputs still contained errors, missing key information, or misleading statements.
- **[Existing, to verify]** Recent reviews of radiology report simplification report large readability gains. Clinically significant errors are infrequent but not zero, and clinician review is still recommended.
- **[Existing, to verify]** Patient studies report better comprehension and shorter reading time. Anxiety is **not always reduced**; it depends on the findings and the patient's health literacy.

**Lab results**
- **[Existing, to verify]** LLMs can misclassify borderline lab values and may apply generic adult reference ranges instead of the range printed on the report. The LabQAR benchmark was created to test lab-value reasoning with reference ranges.

**Shared tasks and datasets**
- **[Existing]** The **BioLaySumm 2025** shared task (BioNLP Workshop at ACL 2025) included translating radiology reports into lay language. Its data came from MIMIC-CXR, PadChest, Open-i and BIMCV-COVID19.
- **[Existing, to verify]** Reported observations from that task:
  - The lay-language targets were generated with an LLM-based method, not written by humans.
  - A fine-tuned T5-large model outperformed a larger LLaMA-3.2-3B model.
  - Naive RAG sometimes introduced noise when the retrieved text did not match the patient's findings.

**Medical RAG**
- **[Existing]** The MedRAG / MIRAGE benchmark (Xiong et al., 2024) showed that:
  - RAG improved LLM accuracy on medical question answering by up to about 18%.
  - **MedCPT** was the strongest single retriever.
  - Combining keyword search (BM25) with MedCPT was the most robust setup.
  - LLMs use information at the start and end of the context better than information in the middle ("lost in the middle").
- **Important:** these results come from **multiple-choice question answering**, not from rewriting a patient's own report. Whether they carry over to our task is an open question (Section 4).

### 3.3 Limitations of current evaluation methods

| Metric | What it measures | Known limitation |
|---|---|---|
| Flesch-Kincaid Grade Level (FKGL), SMOG | Sentence and word length | Easy to game; ignores meaning and correctness |
| ROUGE, BERTScore, SARI | Similarity to a reference text | Needs references; blind to negation and factual errors |
| AlignScore, SummaC | Whether the output is supported by the source (entailment) | Not designed for clinical text; needs validation |
| FActScore-style atomic facts | Share of individual claims that are supported | Treats all facts as equally important |
| RadGraph-F1, GREEN | Clinical entity and error checks for radiology | Radiology only; designed for professional reports |
| PEMAT | Human rating of understandability and actionability | Requires human raters |

---

## 4. Identified Research Gaps

Based on the literature above, we identified these gaps. Each gap leads to a research question we plan to test.

| # | Gap | Basis | Our research question **[Proposed]** |
|---|---|---|---|
| **G1** | Most studies cover **one report type**, usually radiology. We did not find a benchmark covering lab, radiology, pathology and discharge reports together. | Literature search (not yet exhaustive) | How do methods and failure types differ across report types? |
| **G2** | It is unclear **whether RAG helps** patient-facing simplification, and naive RAG may add noise. | BioLaySumm 2025 reports (to verify) | Does retrieving per medical concept beat no RAG and naive whole-report RAG? |
| **G3** | LLMs make **numeric and lab-flag errors**. | Lab-interpretation studies (to verify) | Can rule-based checks remove these errors? |
| **G4** | **Omissions** are a leading safety problem, and omission metrics are new and clinician-focused. | Zaretsky et al. (2024) | Can structured planning and coverage checks prevent critical omissions? |
| **G5** | **Changes in certainty** ("possible" becoming "definite") are rarely measured. | No dedicated study found | How often do LLMs change certainty, and can we detect it? |
| **G6** | Most evaluations use **proxy metrics** such as readability scores, not measured patient understanding. | Review literature (to verify) | Does the system improve measured comprehension without increasing anxiety? |
| **G7** | **Indian report formats and languages** are under-represented. | Literature search | How well does the pipeline handle Indian lab layouts and Hindi output? |

---

## 5. Proposed Solution

**[Proposed]** We propose a **"verify-before-show" pipeline**. The main principle is:

> **The LLM explains; it does not decide.** Facts that can be checked (numbers, units, high/low flags) are handled by deterministic rules. Explanations come from trusted sources. Every output is checked automatically before the patient sees it.

### 5.1 Five design principles

| # | Principle | Why it matters |
|---|---|---|
| P1 | **Rules decide checkable facts.** Lab flags are computed by code against the report's own reference range. | Removes a known LLM weakness (G3) |
| P2 | **Traceability.** Every sentence links back to the report and/or a trusted source. | Patients and reviewers can check claims |
| P3 | **Concept-anchored retrieval.** Retrieve a trusted plain-language explanation for each medical concept found. | Reduces off-topic retrieval noise (G2) |
| P4 | **Plan, then write.** Build a checklist of everything that must be mentioned before generating text. | Prevents omissions by design (G4) |
| P5 | **Verify before showing.** Automatic checks for facts, completeness, numbers, certainty and scope. | Catches errors before they reach the patient (G4, G5) |

### 5.2 What the patient receives

1. **At a glance:** a 2–4 sentence summary.
2. **Your results explained:** each finding or test value in plain language, abnormal items first.
3. **Words you may see:** a glossary of terms from the report.
4. **Questions to ask your doctor.**
5. **When to seek care:** shown only if the report or safety rules call for it.
6. **A standard disclaimer** that this is educational and not medical advice.

---

## 6. Techniques and Methodologies

Each technique below is explained by **what it does** and **why we need it**.

### 6.1 OCR and document parsing

- **What it does:** converts PDFs and photos or scans of reports into machine-readable text and tables. It also records *where* each value appears on the page.
- **Why we need it:** many patient reports, especially lab reports, are scanned or photographed. One misread digit (e.g., "<5.0" read as "15.0") can change the meaning.
- **How [Proposed]:**
  - Use the PDF's embedded text when it exists.
  - Use layout-aware OCR for scans.
  - Keep page coordinates so the interface can highlight the source of every value.

### 6.2 Document classification

- **What it does:** identifies the report type: lab, radiology, pathology, discharge summary, clinical note, or mixed.
- **Why we need it:** each type has a different structure and different risks, so each needs its own extraction schema and output template.
- **How [Proposed]:** a zero-shot LLM classifier first; a small fine-tuned classifier later if speed or cost becomes an issue.

### 6.3 Structured information extraction

- **What it does:** converts the report into a structured record, the **Report Intermediate Representation (IR)**, which every later step uses.
- **Why we need it:** structured data can be checked by code, used to plan the explanation, and used to detect omissions.
- **How [Proposed]:** the LLM extracts fields with **schema-constrained output**, so it must produce valid structured data.

| Record type | Fields |
|---|---|
| Lab result | Test name, standard code (LOINC), value, unit, reference range, printed flag, computed flag, critical flag, source location |
| Finding | Medical concept, body location, side (left/right), size, status (present / absent / possible / past), exact hedge wording, source location |
| Other | Impression, recommendations and follow-up, medications, warning signs |

**Supporting steps:**
- **Terminology linking:** maps terms to standard medical concepts (UMLS / SNOMED CT) and to consumer-friendly synonyms (the Consumer Health Vocabulary).
- **Negation and certainty detection:** separates "no evidence of pneumonia" from "possible pneumonia".
- **Rule-based checks [Proposed]:**
  - Convert units.
  - Compare values with the printed reference range.
  - Apply critical-value rules.
  - Flag cases where the lab's printed flag disagrees with the computed flag, which suggests an OCR error.

### 6.4 Embeddings

- **What they do:** convert text into numeric vectors so that texts with similar meaning have similar vectors.
- **Why we need them:** to find the right explanation even when the wording differs (e.g., "renal" vs. "kidney").
- **How [Proposed]:** use a biomedical retrieval model (MedCPT) for English, and a multilingual model (BGE-M3) for possible Hindi or Indian-language support.

### 6.5 Vector search

- **What it does:** stores embeddings in a vector database and quickly finds the passages closest to a query.
- **Why we need it:** the knowledge base will contain thousands of passages, and we need fast, filterable search.
- **How [Proposed]:** **hybrid search** that combines keyword search (BM25, good for exact medical terms) with vector search (good for meaning), merged with Reciprocal Rank Fusion. This follows the MedRAG finding that combining the two was most robust **[Existing]**. A reranker model then reorders the top results for precision.

### 6.6 Retrieval-Augmented Generation (RAG)

- **What it does:** gives the LLM relevant trusted text at generation time, so explanations come from approved sources rather than the model's memory.
- **Why we need it:** to explain medical terms accurately and consistently, and to cite where each explanation came from.
- **How [Proposed] (concept-anchored RAG):**
  1. For **each concept** in the IR (e.g., "elevated ALT"), retrieve a short plain-language explanation from a curated knowledge base.
  2. Remove passages about conditions the report does not mention.
  3. Give the LLM a **plan** (the checklist from the IR) and the retrieved explanations.
  4. The LLM writes each item in plain language and cites the report location and the source passage.

### 6.7 Fact verification

- **What it does:** checks the generated explanation before it is shown.
- **Why we need it:** to catch hallucinations, omissions, numeric errors and certainty changes. Studies identify these as the main safety risks **[Existing]**.
- **How [Proposed]:**

| Check | Question it answers | Method |
|---|---|---|
| Numeric consistency | Does every number match the report? | Rule-based |
| Coverage | Is every abnormal result, finding and recommendation mentioned? | Rule-based + similarity matching |
| Faithfulness | Is each claim supported by the report or a trusted source? | Split into atomic claims, then entailment (NLI) model + LLM judge |
| Certainty preservation | Did "possible" stay "possible"? | Rules + model |
| Scope | Does the text avoid diagnosis, prognosis and treatment advice? | Classifier + keyword rules |
| Readability | Is the text at about grade 6–8? | Readability formulas + jargon ratio |

If a check fails, the system **regenerates** with specific feedback (e.g., "the potassium result is missing"). After repeated failures it shows a **safe fallback**: a simple results table and glossary, with a recommendation to discuss the report with a doctor.

---

## 7. Tools and Technologies

All choices are **[Proposed]**. Model versions change quickly and will be confirmed when implementation starts.

| Category | Tool | What it does | Why we chose it |
|---|---|---|---|
| **LLM (main)** | Qwen3 instruct models (8B–32B) | Extraction and explanation | Open weights, Apache 2.0 licence, strong multilingual ability, can run locally |
| **LLM (medical alternative)** | MedGemma (4B / 27B) | Medically tuned open model | Trained for medical text and images |
| **LLM (comparison only)** | A commercial frontier model | Upper-bound baseline | Only with public or synthetic data, for privacy |
| **OCR / parsing** | Docling (+ RapidOCR); PaddleOCR-VL as an option | PDF and scan parsing, table extraction | Docling is MIT-licensed and runs on CPU; PaddleOCR-VL is reported to handle messy scans better |
| **Terminology linking** | MedCAT, or scispaCy + QuickUMLS | Maps terms to UMLS / SNOMED concepts | Handles context and abbreviations |
| **Vocabularies** | UMLS, SNOMED CT, LOINC, Consumer Health Vocabulary | Standard medical codes and lay terms | Industry standards; free licences with registration |
| **Embeddings** | MedCPT; BGE-M3 | Text-to-vector conversion | MedCPT performed best in MedRAG **[Existing]**; BGE-M3 is multilingual |
| **Reranker** | MedCPT cross-encoder or BGE reranker | Reorders search results | Improves precision of the top results |
| **Vector database** | Qdrant (alternatives: FAISS, pgvector) | Stores and searches vectors | Supports hybrid search and metadata filters |
| **Model serving** | vLLM (Ollama / llama.cpp for laptops) | Runs LLMs efficiently | Fast; supports schema-constrained output |
| **Pipeline orchestration** | LangGraph | Manages steps and the check-and-retry loop | Explicit control flow suits verification loops |
| **Fact checking** | AlignScore + an LLM judge | Faithfulness scoring | Combines a cheap check with a stronger one |
| **Privacy** | Microsoft Presidio | Detects and removes personal identifiers | Open source and customizable |
| **Translation (optional)** | IndicTrans2 or a multilingual LLM | Hindi and Indian-language output | IndicTrans2 is built for Indian languages |
| **Knowledge sources** | MedlinePlus (incl. the MedlinePlus Connect API), NCI Dictionary of Cancer Terms, README lay definitions | Trusted plain-language explanations | Authoritative; licences checked per source |
| **Prototype UI** | Streamlit or Gradio | Demo and user studies | Quick to build |

**Estimated hardware [Proposed, approximate]:** an 8B model (4-bit) needs a GPU with about 8–12 GB of memory. A 27–32B model (4-bit) needs about 20–24 GB.

---

## 8. Proposed System Architecture

### 8.1 Pipeline diagram

```mermaid
flowchart TD
    A["Patient uploads report (PDF / image / text)"] --> B["1. OCR and parsing"]
    B --> C["2. Privacy: remove personal identifiers"]
    C --> D["3. Document classification"]
    D --> E["4. Structured extraction (Report IR)"]
    E --> F["5a. Rule-based checks: units, ranges, critical values"]
    E --> G["5b. Terminology linking and certainty detection"]
    F --> H["6. Safety router"]
    G --> H
    G --> I["7. Concept-anchored RAG (hybrid search + reranking)"]
    KB[("Trusted knowledge base")] --> I
    H --> J["8. Plan-then-write explanation with citations"]
    I --> J
    J --> K{"9. Fact verification"}
    K -- "fails: retry with feedback" --> J
    K -- "passes" --> L["10. Patient-friendly output (optional translation)"]
    K -- "repeated failure or critical case" --> M["Safe fallback + advise doctor review"]
```

### 8.2 Component roles

| Layer | Components | Main responsibility |
|---|---|---|
| **Input** | OCR, privacy filter, classifier | Get clean, private, typed text |
| **Understanding** | Structured extraction, terminology linking, certainty detection | Turn text into checkable facts |
| **Rules and safety** | Rule-based checks, safety router | Decide flags; handle critical or sensitive findings |
| **Knowledge** | Knowledge base, embeddings, hybrid search, reranker | Provide trusted explanations |
| **Generation** | Planner + LLM writer | Produce plain-language text with citations |
| **Verification** | Fact, coverage, number, certainty and scope checks | Block unsafe output |
| **Output** | Layered explanation, glossary, translation, UI | Present results clearly |

### 8.3 Safety router [Proposed]

| Trigger | Example | System behaviour |
|---|---|---|
| Critical lab value | Very high potassium | Clear, calm message to contact a doctor promptly; no speculation |
| Suspected cancer | "Suspicious for malignancy" | Neutral wording; no prognosis; encourage discussion with the doctor |
| Urgent recommendation | "Urgent clinical correlation" | Highlighted at the top |
| Sensitive context | Children, pregnancy | Extra caution; optional clinician review |

---

## 9. Step-by-Step Implementation Plan

```mermaid
flowchart LR
    P0["Phase 0: Setup and access"] --> P1["Phase 1: Data and benchmark"]
    P1 --> P2["Phase 2: Baselines"]
    P2 --> P3["Phase 3: Core pipeline"]
    P3 --> P4["Phase 4: Model fine-tuning"]
    P4 --> P5["Phase 5: Human evaluation"]
    P5 --> P6["Phase 6: Paper and demo"]
```

| Phase | Duration (est.) | Key activities | Exit criteria |
|---|---|---|---|
| **0. Setup and access** | 2–3 weeks | Finalize scope; apply for data access (PhysioNet, UMLS); check knowledge-source licences; consult the ethics committee; verify all "to verify" findings against original papers | Data access approved; verified reference list |
| **1. Data and benchmark** | 4–6 weeks | Collect public and synthetic reports; write annotation guidelines; clinicians annotate key facts, severity and certainty | At least 150 annotated reports with acceptable agreement between annotators |
| **2. Baselines** | 2–3 weeks | Test plain LLM prompting with and without naive RAG on 2–3 models; build the evaluation scripts | Baseline scores and a catalogue of error types |
| **3. Core pipeline** | 6–8 weeks | Build OCR, classification, extraction, rule checks, terminology linking, knowledge base, concept-anchored RAG, plan-then-write and verification, adding and testing one component at a time | Full pipeline runs end to end; each component evaluated |
| **4. Model fine-tuning (optional)** | ~4 weeks | Fine-tune a small model (QLoRA) on simplification data; optionally use verifier feedback for preference tuning | Comparison of small fine-tuned vs. large prompted models |
| **5. Human evaluation** | 4–6 weeks | Blinded clinician review; pilot patient comprehension study (after ethics approval) | Statistical analysis complete |
| **6. Paper and demo** | 3–4 weeks | Write the paper; prepare the demo; release the benchmark if licences allow | Paper submitted |

**Build order within Phase 3 [Proposed]:** each step is added and measured separately, so we can show what each component contributes.

1. Plain LLM baseline
2. \+ structured extraction and rule-based checks
3. \+ concept-anchored RAG
4. \+ plan-then-write
5. \+ fact verification (full system)

---

## 10. Dataset Requirements and Sources

### 10.1 What data we need

| Need | Purpose |
|---|---|
| Real or realistic **medical reports** of all five types | System input and testing |
| **Expert-written simplifications** (where available) | Training and reference comparison |
| **Term-to-lay-definition resources** | Knowledge base for RAG |
| **Medical vocabularies** | Terminology linking and lab-test coding |
| **A clinician-annotated gold set** | Reliable evaluation |

### 10.2 Candidate sources

| Dataset / resource | Content | Access | Planned use |
|---|---|---|---|
| **MIMIC-IV-Note** | Discharge summaries and radiology reports (US hospital) | Credentialed (PhysioNet training + data use agreement) | Discharge and radiology input; **local models only** |
| **MIMIC-CXR** | Chest X-ray reports | Credentialed | Radiology input |
| **Open-i (Indiana University chest X-rays)** | Public radiology reports | Public | Open experiments |
| **BioLaySumm 2025 radiology data** | Expert report → lay report pairs | Public (open track) | Fine-tuning and comparison (lay targets are LLM-generated) |
| **PLABA** | Biomedical abstracts → plain language | Public | Additional simplification data |
| **README** | Medical term → lay definition pairs | Check licence | Knowledge base |
| **UMLS, SNOMED CT, LOINC, Consumer Health Vocabulary** | Medical vocabularies and lay terms | Free licences (registration) | Terminology linking |
| **MedlinePlus** | Consumer health and lab test explanations | Public (attribution; some content is licensed, to check) | Knowledge base |
| **MedNLI, RadGraph** | Clinical inference and radiology annotations | Credentialed | Building and testing the verifier |
| **Synthea** | Synthetic patient records and lab values | Open | Synthetic lab reports |
| **New: Indian lab and radiology reports [Proposed]** | Real (de-identified, with consent) or realistic synthetic reports | Partner lab or hospital + ethics approval | Fill the gap in Indian formats |

### 10.3 Gold evaluation set [Proposed]

- **Size:** 300–500 reports. Mix of report types, digital vs. scanned inputs, and normal / abnormal / critical cases.
- **Annotations by clinicians:**
  - Key facts, each with a severity level (critical / important / minor).
  - Certainty class for each finding.
  - The correct structured extraction.
- **Quality:** at least 20% of reports annotated by two people, with inter-annotator agreement reported.
- **Stress tests:** synthetic variants with borderline values, unit variations, missing reference ranges and OCR noise.

---

## 11. Evaluation Strategy

We will evaluate at four levels, from the individual components up to real users.

```mermaid
flowchart LR
    A["Level 1: Component tests"] --> B["Level 2: Automatic end-to-end metrics"]
    B --> C["Level 3: Clinician review"]
    C --> D["Level 4: Patient comprehension study"]
```

### 11.1 Metrics

| Level | What we measure | Metric |
|---|---|---|
| **1. Components** | OCR accuracy | Exact match of values, units and ranges |
| | Extraction | Precision / recall / F1 per field |
| | Lab flags | Accuracy vs. gold flags |
| | Retrieval | Recall@k, nDCG |
| **2. End-to-end (automatic)** | Faithfulness | Share of claims supported by the source; contradiction rate |
| | Completeness | **Severity-weighted omission rate [Proposed]** and critical-omission rate |
| | Certainty | **Certainty-preservation accuracy [Proposed]** |
| | Numbers | Numeric error rate |
| | Citations | Citation precision and recall |
| | Readability (secondary) | FKGL, SMOG, jargon ratio |
| **3. Clinicians** (blinded) | Accuracy, completeness, potential for harm, scope, understandability | Rating scales; PEMAT |
| **4. Patients** (with ethics approval) | Real understanding and emotional impact | Comprehension quiz, teach-back, anxiety questionnaire, trust, reading time |

**Severity-weighted omission rate [Proposed]:**

$$\text{SWOR} = \frac{\sum_i w_i \cdot \text{omitted}_i}{\sum_i w_i}$$

Here $w_i$ is the severity weight of key fact $i$, and $\text{omitted}_i$ is 1 if the fact is missing from the output and 0 otherwise. Missing a critical fact therefore counts much more than missing a minor detail.

### 11.2 Experimental comparisons [Proposed]

| ID | System variant | Tests |
|---|---|---|
| B0 | Original report (no AI) | Reference point |
| B1 | Plain LLM prompting | Typical chatbot approach |
| B2 | B1 + naive RAG (whole-report search) | Whether naive RAG helps or adds noise (G2) |
| S1 | + structured extraction + rule checks | Value of rules for numbers (G3) |
| S2 | + concept-anchored RAG | Our retrieval idea (G2) |
| S3 | + plan-then-write | Omission prevention (G4) |
| S4 | + fact verification (**full system**) | Verification value (G4, G5) |
| S5 | S4 with a small fine-tuned model | Small vs. large models |

Results will be reported **per report type** (G1). Statistical tests will use paired comparisons with confidence intervals. LLM-based judges will be checked against clinician ratings before we rely on them.

---

## 12. Challenges and Limitations

| Challenge | Impact | Planned mitigation |
|---|---|---|
| **OCR errors** on poor scans | Wrong values | Compare printed vs. computed flags; ask the user to confirm doubtful values; highlight source locations |
| **Variable reference ranges** (by lab, age, sex) | Wrong high/low judgement | Always use the range printed on the report; label any default ranges clearly |
| **Hallucinations and omissions** | Patient harm | Plan-then-write, verification checks, safe fallback |
| **Retrieval noise** | Irrelevant or alarming content | Concept-anchored retrieval and filtering |
| **Scarce gold data** | Hard to evaluate reliably | Build our own annotated benchmark |
| **Clinician time is expensive** | Limits evaluation size | Use validated automatic checks for scale; clinicians for a subset |
| **Privacy and regulation** (India's DPDP Act; medical device rules) | Legal risk | Local models, de-identification, consent; position the system as educational; legal review before any deployment |
| **Licensing of knowledge sources** | Cannot reuse some content | Check each source; prefer public-domain government content |
| **Multilingual output** | Translation errors | Translate after verification; bilingual expert review |
| **Emotional impact** | Anxiety from serious findings | Safety router, careful wording, encourage doctor discussion |

**Limitations of this study:**
- The system will be a **research prototype, not a certified medical device**.
- Results on US datasets may not transfer directly to Indian reports.
- The patient study will be small and may not represent all literacy levels.
- Automatic metrics are approximations; human judgement remains the reference standard.
- Several background findings are still marked "to verify".

---

## 13. Expected Outcomes

These are **goals and hypotheses, not results**.

| # | Expected outcome | Type |
|---|---|---|
| 1 | A working prototype that explains five types of medical reports in plain language | Software |
| 2 | A clinician-annotated **multi-report-type benchmark** with severity-weighted key facts | Dataset |
| 3 | Evidence on **whether concept-anchored RAG** improves accuracy compared with naive RAG and no RAG | Research finding |
| 4 | Evidence on whether **rule checks, planning and verification** reduce numeric errors, omissions and certainty changes | Research finding |
| 5 | Two proposed metrics: **severity-weighted omission rate** and **certainty-preservation accuracy** | Method |
| 6 | A comparison of **small local models vs. large models**, relevant to privacy-friendly deployment | Research finding |
| 7 | An academic paper (possible venues: BioNLP Workshop, ML4H, AMIA, JAMIA, JMIR) | Publication |

**Hypotheses to test [Proposed]:**
- **H1:** Failure types differ by report type: numbers for lab reports, omissions for narrative reports.
- **H2:** Concept-anchored RAG reduces unsupported statements compared with naive RAG.
- **H3:** Rule-based flag computation removes nearly all lab-flag errors on correctly parsed reports.
- **H4:** Plan-then-write with coverage checks greatly reduces critical omissions compared with plain prompting.
- **H5:** Plain LLMs change certainty in a measurable share of hedged findings, and our checks reduce this.

---

## 14. Research References

These references were identified during our literature search. Entries marked *(details to verify)* need their full bibliographic details confirmed from the original source before formal citation. No reference has been invented; where author details are uncertain, only the work itself is named.

**Patient-facing simplification studies**
1. Zaretsky J., et al. *Generative Artificial Intelligence to Transform Inpatient Discharge Summaries to Patient-Friendly Language and Format.* JAMA Network Open, 2024.
2. Jeblick K., et al. *ChatGPT makes medicine easy to swallow: an exploratory case study on simplified radiology reports.* European Radiology, 2024.
3. Systematic review / meta-analysis of LLM-based radiology report simplification, 2025. *(exact citation to identify)*

**Shared tasks and datasets**
4. BioLaySumm 2025 Shared Task overview, BioNLP Workshop at ACL 2025. *(author list to verify)*
5. Attal K., et al. *A dataset for plain language adaptation of biomedical abstracts (PLABA).* Scientific Data, 2023.
6. README: medical jargon and lay-definition dataset, ACL Anthology, 2024. *(details to verify)*
7. LabQAR: laboratory test question answering with reference ranges benchmark. *(details to verify)*
8. Johnson A., et al. *MIMIC-IV, a freely accessible electronic health record dataset.* Scientific Data, 2023.
9. Johnson A., et al. *MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports.* Scientific Data, 2019.

**Retrieval and RAG**
10. Lewis P., et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS, 2020.
11. Xiong G., Jin Q., Lu Z., Zhang A. *Benchmarking Retrieval-Augmented Generation for Medicine.* Findings of ACL, 2024.
12. Jin Q., et al. *MedCPT: Contrastive Pre-trained Transformers with large-scale PubMed search logs for zero-shot biomedical information retrieval.* Bioinformatics, 2023.
13. Chen J., et al. *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings.* 2024.
14. Cormack G., Clarke C., Büttcher S. *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods.* SIGIR, 2009.
15. Liu N., et al. *Lost in the Middle: How Language Models Use Long Contexts.* TACL, 2024.

**Evaluation and fact verification**
16. Zha Y., et al. *AlignScore: Evaluating Factual Consistency with a Unified Alignment Function.* ACL, 2023.
17. Laban P., et al. *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization.* TACL, 2022.
18. Min S., et al. *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.* EMNLP, 2023.
19. Jain S., et al. *RadGraph: Extracting Clinical Entities and Relations from Radiology Reports.* NeurIPS Datasets and Benchmarks, 2021.
20. Ostmeier S., et al. *GREEN: Generative Radiology Report Evaluation and Error Notation.* 2024.
21. Shoemaker S., Wolf M., Brach C. *Development of the Patient Education Materials Assessment Tool (PEMAT).* Patient Education and Counseling, 2014.
22. Omission-detection methods for clinical summaries (e.g., MED-OMIT). *(details to verify)*

**Medical NLP tools and vocabularies**
23. Neumann M., et al. *ScispaCy: Fast and Robust Models for Biomedical Natural Language Processing.* BioNLP Workshop, 2019.
24. Kraljevic Z., et al. *Multi-domain clinical natural language processing with MedCAT.* Artificial Intelligence in Medicine, 2021.
25. Soldaini L., Goharian N. *QuickUMLS: a fast, unsupervised approach for medical concept extraction.* MedIR Workshop, SIGIR, 2016.
26. Chapman W., et al. *A simple algorithm for identifying negated findings and diseases in discharge summaries (NegEx).* Journal of Biomedical Informatics, 2001.
27. Zeng Q., Tse T. *Exploring and developing consumer health vocabularies.* JAMIA, 2006.
28. NoteAid: lay-definition linking system for EHR notes (Yu lab, UMass). *(details to verify)*

**Models and model adaptation**
29. Sellergren A., et al. *MedGemma Technical Report.* 2025.
30. Arora R., et al. *HealthBench: Evaluating Large Language Models Towards Improved Human Health.* OpenAI, 2025.
31. Dettmers T., et al. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS, 2023.
32. Rafailov R., et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS, 2023.
33. Gala J., et al. *IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages.* TMLR, 2023.
34. Auer C., et al. *Docling Technical Report.* 2024.

**Documentation and regulation**
35. U.S. National Library of Medicine. *MedlinePlus Connect: Web Service documentation.*
36. Government of India. *Digital Personal Data Protection Act, 2023* and associated Rules.
37. Central Drugs Standard Control Organisation (CDSCO). *Guidance on Medical Device Software.* *(details to verify)*

---

*End of report.*
