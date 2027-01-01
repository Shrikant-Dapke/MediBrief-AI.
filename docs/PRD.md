# Medibrief AI — Product Requirements Document (PRD)

**Version:** 2.1 · **Status:** Active Specification (NVIDIA NIM Only — Model Strategy Finalized)

**Foundation References:** [research_report.md](research_report.md) · [zero_cost_build_plan.md](zero_cost_build_plan.md) · [DECISION_LOG.md](DECISION_LOG.md)

---

## 1. Product Vision & Positioning

**Medibrief AI** (*"Understand your medical report. Verify every explanation."*) is a **Portfolio + Academic Research + Demonstration** prototype: a high-quality, cloud-powered medical report explanation assistant that anyone can run and demonstrate without downloading or installing an LLM locally. It combines **NVIDIA NIM** free developer access for all permitted LLM reasoning and explanation with local deterministic document intelligence, clinical validation rules, concept-anchored biomedical RAG, and six-stage automated verification.

Medibrief AI makes **no paid API dependencies** and **no paid production deployment claims**. It behaves like a clean, minimal conversational assistant purpose-built for explaining synthetic and openly licensed medical reports. Users upload a permitted medical document (PDF or image) into a chat thread, ask what they want explained, receive a clear, source-grounded, verified plain-language explanation, and continue asking follow-up questions while Medibrief AI retains the document's structured context.

### Core Philosophy
- **Verify Before Show:** Every generated explanation is automatically checked locally for numeric accuracy, missing findings, medical certainty preservation, clinical scope safety, and unsupported claims before being shown.
- **The LLM explains; it does not decide:** Checkable numerical facts (high/low/normal/critical lab flags) are computed deterministically against the reference ranges printed on the uploaded report. Medical context comes from curated public health sources (MedlinePlus, LOINC, NCI Dictionary, CHV).
- **NVIDIA NIM Only for LLM Inference — Strictly Gated by Privacy:** NVIDIA NIM (`https://integrate.api.nvidia.com/v1`) is the sole LLM provider, strictly permitted for **`SYNTHETIC`** and **`PUBLIC`** datasets. **`PRIVATE_REAL`** and **`CREDENTIALED`** documents, extracted private `ReportIR`, patient identifiers, and private conversation context are **prohibited** from NVIDIA endpoints and hard-rejected at both router and provider boundaries with zero silent downgrade or fallback.
- **Patient education, never clinical diagnosis:** Medibrief AI helps readers understand report language and prepare questions for clinicians. It never diagnoses disease, predicts prognosis, prescribes medication, or recommends treatment changes.

### Explicit Non-Goals
Medibrief AI is **NOT**:
- A hospital management system (HMS), Electronic Health Record (EHR), or clinical portal.
- A multi-panel analytics dashboard, chart-heavy health tracker, or BI tool.
- A certified medical device (SaMD), commercial healthcare SaaS, or paid production service for real patients.
- A cloud tool that transmits private patient health records or credentialed clinical datasets to external AI APIs.

---

## 2. Target Users & Personas

| Persona | Profile | Primary Goals | Key Pain Points |
|---|---|---|---|
| **P1: Patient Education / Synthetic Demo User** | Explores medical report understanding workflows using synthetic or openly licensed sample reports via a calm chat interface. | Understand lab/radiology/pathology language, see report-range flags clearly, learn jargon definitions, and prepare doctor questions. | Jargon ("hepatic steatosis", "SGPT"), unclear abbreviations, anxiety from unexplained flags, and untrustworthy generic chatbot guesses. |
| **P2: Privacy-Conscious Evaluator / Engineer** | Runs Medibrief AI on a standard Windows laptop without deploying heavy local LLMs, while verifying strict technical blocks against accidental cloud PHI transmission. | Run deterministic OCR, rules, RAG, verification, and NVIDIA NIM synthetic/public inference cleanly while guaranteeing `PRIVATE_REAL`/`CREDENTIALED` inputs never leave the machine. | Avoiding both heavy local LLM VRAM bottlenecks and accidental PHI leakage to cloud APIs. |
| **P3: Clinical / NLP Researcher** | Evaluates research gaps G1–G7 and hypotheses H1–H5 ([research_report.md](research_report.md)) across synthetic and public multi-report datasets (`Open-i`, `BioLaySumm`, `PLABA`, synthetic US/Indian labs). | Measure numeric accuracy, omissions (`SWOR`), certainty preservation, and concept-anchored RAG gains cleanly across configurable NVIDIA NIM models. | Reproducible ablation benchmarks comparing plain prompting vs. deterministic rules + concept-anchored RAG + 6-stage verification. |

---

## 3. Product Scope & Release Phasing

Medibrief AI follows a **lab-report-first** vertical delivery strategy:

| Release | Document Types Supported | Core Capabilities |
|---|---|---|
| **Release 1 (MVP — Milestones M0–M5)** | **Blood & Laboratory Test Reports** (CBC, LFT, KFT, Lipid Profile, Thyroid, HbA1c/Glucose; US & Indian synthetic/public formats; native PDF & scanned PDF/images) | Conversational Streamlit UI, PDF/image upload with preview, inline processing status, **NVIDIA-NIM-only** LLM layer (dynamic `/v1/models` verification), fail-closed privacy rejection of `PRIVATE_REAL`/`CREDENTIALED`, local deterministic OCR/rules/concept-anchored RAG/6-stage verification, multi-turn chat, local PostgreSQL persistence. |
| **Release 2 (Expansion — Milestone M6A–C)** | **Public/Synthetic Radiology Reports (`Open-i`, `BioLaySumm`), Pathology Reports, Discharge Summaries, Clinical Notes** | Narrative finding extraction, `medspaCy` ConText negation & hedge preservation, malignancy/urgent safety routing, medication & follow-up checklist extraction. *(Note: Credentialed datasets such as MIMIC remain blocked from NVIDIA NIM.)* |
| **Release 3 (Research & Multilingual — Milestone M6D–F)** | **Multi-Report Synthetic/Public Benchmarks + Hindi Output** | Multilingual retrieval (`BGE-M3`) + post-verification Hindi translation, ablation benchmarks (`B1`–`S4`), blinded clinician PEMAT evaluation on synthetic/public sets. |

---

## 4. Core User Journeys

### Journey 1: Uploading a Permitted Synthetic/Public Lab Report & Receiving a Verified Explanation
1. User opens Medibrief AI and lands directly in a clean new chat screen (no onboarding wizard, no dashboard clutter).
2. User selects a bundled synthetic/public sample or attaches a permitted synthetic/public lab report (PDF or image) in the chat composer.
3. An attachment preview chip (filename, file type icon, size, remove `×` button) appears above the input box before sending.
4. User asks *"Explain this medical report in simple language"* and submits.
5. Medibrief AI shows inline processing stages (*Reading document locally -> Scrubbing PII -> Extracting structured results via NVIDIA NIM -> Checking printed reference ranges -> Retrieving MedlinePlus context -> Verifying accuracy locally*).
6. Medibrief AI renders a structured, readable chat explanation: overall summary, flagged results first with subtle non-alarming badges, plain-language definitions, clear separation of *"From Your Report"* vs. *"General Medical Context"*, inline citations (`[Report p.1]`, `[MedlinePlus: ALT]`), suggested doctor questions, and disclaimer.

### Journey 2: Multi-Turn Follow-Up Questions Retaining Document Context
1. Continuing in the same thread, user asks: *"What does the high ALT value mean?"*
2. Medibrief AI reuses the persisted `ReportIR` from local PostgreSQL (zero repeat OCR), retrieves focused MedlinePlus ALT passages locally, generates a verified answer via NVIDIA NIM, and runs local verification before display.
3. User asks: *"Should I stop taking a statin because of this?"* -> Medibrief AI refuses treatment directives (`SAFE-01`) and provides a constructive clinician discussion question.

### Journey 3: Prohibited `PRIVATE_REAL` or `CREDENTIALED` Privacy Block
1. A document is classified as `PRIVATE_REAL` (the fail-closed default for arbitrary uploads) or `CREDENTIALED` (e.g., MIMIC).
2. Both `LLMRouter` (Gate 1) and `NvidiaNimProvider` (Gate 2) **unconditionally reject** any NVIDIA NIM inference attempt with `PrivacyViolationError` and **zero** outbound HTTP requests.
3. Medibrief AI informs the user clearly that private/credentialed reports cannot be transmitted to NVIDIA NIM cloud endpoints — never silently downgrading privacy or falling back to another cloud endpoint.

### Journey 4: Critical Value or Urgent Clinical Finding
1. A permitted synthetic/public report contains a critical lab threshold (e.g., critical hyperkalemia or severe hypoglycemia) or urgent clinical wording.
2. Medibrief AI's deterministic local Safety Router prepends a calm, clear notice advising prompt review by a healthcare professional without speculation or prognosis.

### Journey 5: OCR Uncertainty or Missing Reference Ranges
1. If a printed lab flag (`H`/`L`) contradicts Medibrief AI's deterministic range calculation, Medibrief AI emits an `ocr_mismatch_warning` asking the user to double-check that row on the original report.
2. If a test row omits a printed reference range, Medibrief AI sets `NO_REFERENCE_RANGE` and refuses to invent one (`FR-12`, `SAFE-02`).

### Journey 6: Resuming Previous Conversations
1. User clicks a previous conversation in the left sidebar.
2. Medibrief AI reloads chat history and the persisted sanitized `ReportIR` from local PostgreSQL so follow-up questions continue seamlessly.

### Journey 7: Non-Medical, Unreadable, or General Terminology Queries
1. Non-medical or unreadable uploads are rejected gracefully without fabricating results.
2. General medical terminology questions without a document (*"What does HbA1c measure?"*) are answered using local MedlinePlus/NCI retrieval + NVIDIA NIM (`SYNTHETIC`/`PUBLIC` educational context) with citations and disclaimer.

---

## 5. UI/UX Requirements

- **Minimal ChatGPT-Style Workspace:** Collapsible left sidebar (New Chat, previous conversations, rename/delete, Light/Dark theme, clear privacy mode indicator), single centered conversation column (~760–840px), inline `st.status` processing block, sticky bottom composer with PDF/image attachment preview, inline citations + collapsed *"View extracted values & sources"* expander.
- **Public Demo Safety (`MEDIBRIEF_ENV=hf_demo`):** Arbitrary user file uploads are disabled; users select strictly from pre-bundled `SYNTHETIC` sample reports.
- **Visual Rules:** Subtle, non-alarming medical status badges (`Above report range`, `Below report range`, `Within report range`, `Needs verification`); zero dashboard cards, hospital portals, analytics tabs, or unrequested charts.

---

## 6. Functional Requirements

| ID | Category | Requirement | Priority | Release |
|---|---|---|---|---|
| **FR-01** | Upload & Input | Support PDF (`.pdf`) and image (`.png`, `.jpg`, `.jpeg`, `.webp`) uploads with safe size/page caps (`<= 20 MB`, `<= 25 pages`). Default all arbitrary uploads fail-closed to `PRIVATE_REAL`; disable arbitrary uploads in `hf_demo` mode. | Must | R1 |
| **FR-02** | Attachment Preview | Display pre-send attachment preview chip (filename, type, size, remove action). | Must | R1 |
| **FR-03** | Processing Status | Display real-time local + NVIDIA NIM processing stages inside the active chat turn. | Must | R1 |
| **FR-04** | Local Document Parsing | Extract text, tables, and bounding boxes locally using `pypdfium2` fast path -> `Docling` (TableFormer + RapidOCR) -> `PaddleOCR` fallback. | Must | R1 |
| **FR-05** | Document Classification | Classify permitted documents via NVIDIA NIM (`ModelRole.CLASSIFICATION`) into `lab_report`, `radiology`, `pathology`, `discharge_summary`, `clinical_note`, `mixed`, `non_medical`, or `unreadable`. | Must | R1/R2 |
| **FR-06** | Structured Extraction | Extract permitted documents into a validated Pydantic `ReportIR` using NVIDIA NIM (`ModelRole.EXTRACTION`) with OpenAI `response_format: json_schema`. | Must | R1/R2 |
| **FR-07** | Deterministic Lab Rules | Normalize units (`pint`), compare values strictly against printed reference ranges, evaluate `critical_values.yaml`, and flag printed-vs-computed OCR mismatches locally. | Must | R1 |
| **FR-08** | Local Concept-Anchored RAG | Retrieve plain-language context per concept locally using `bm25s` + `MedCPT` + Qdrant Local + RRF + `MedCPT-Cross-Encoder` over MedlinePlus/LOINC/NCI/CHV. | Must | R1 |
| **FR-09** | Structured Chat Explanation | Generate plain-language explanations via NVIDIA NIM (`ModelRole.WRITER`) with overall summary, flagged results first, jargon definitions, separated report facts vs. general education, doctor questions, and disclaimer. | Must | R1 |
| **FR-10** | Multi-Turn Follow-Up | Retain `ReportIR` and conversation history in local PostgreSQL across turns without re-running OCR. | Must | R1 |
| **FR-11** | Citations & Traceability | Cite report locations (`[Report p.X]`) and trusted knowledge sources (`[MedlinePlus]`) for every clinical claim. | Must | R1 |
| **FR-12** | Uncertainty & Missing Data | Never invent missing values, units, reference ranges, or findings; preserve hedged clinical wording. | Must | R1/R2 |
| **FR-13** | Critical Safety Routing | Deterministically detect critical lab thresholds and urgent findings locally and prepend calm prompt-review messaging. | Must | R1/R2 |
| **FR-14** | Local Verify-Before-Show & Safe Fallback | Run all 6 local verification checks (numbers, coverage, local `DeBERTa-v3` NLI, certainty, clinical scope, readability); retry `<= 2` times; emit deterministic Safe Fallback on persistent failure. | Must | R1 |
| **FR-15** | Local Conversation History | Persist conversations, messages, sanitized `ReportIR`, citations, and verification audits in local PostgreSQL 16. | Must | R1 |

---

## 7. Non-Functional Requirements

| ID | Category | Target / Constraint |
|---|---|---|
| **NFR-01** | Strict Privacy Isolation (NVIDIA NIM Only) | `SYNTHETIC` and `PUBLIC` workloads may call NVIDIA NIM. `PRIVATE_REAL` and `CREDENTIALED` data, extracted private `ReportIR`, patient identifiers, and private conversation context are **hard-blocked** at both router and provider boundaries with **0 outbound HTTP calls**, no fallback, no silent downgrade, and no cache/log bypass. |
| **NFR-02** | Laptop Executability (No Local LLMs) | Must run cleanly on a Windows laptop (~16 GB RAM, Intel i5-13450HX, Python 3.12 via `uv`) with **zero** local LLM runtime or GPU LLM VRAM requirements; non-LLM OCR, Presidio, MedCPT, DeBERTa-v3, Qdrant Local, and PostgreSQL run locally. |
| **NFR-03** | Live Model Verification | Never hardcode unverified NVIDIA NIM model IDs; role models are configurable via `.env` and verifiable against live `GET /v1/models`. |
| **NFR-04** | Zero-Cost Research & Demo Discipline | Exclusively free NVIDIA API developer access (respecting non-commercial/non-production NVIDIA API Trial Terms and dynamic rate limits) + free open-source local supporting tools (`$0`, zero paid API dependencies, no paid production deployment claims). |
| **NFR-05** | Numeric & Flag Accuracy | `100%` deterministic lab-flag accuracy on correctly parsed rows; `0` fabricated or altered numeric values. |
| **NFR-06** | Omission Prevention | `0` missed abnormal or critical lab findings on full-report explanations passing the verifier gate. |
| **NFR-07** | Readability | Mean Flesch-Kincaid Grade Level (FKGL) `<= 8.0` (target Grade 6–8). |
| **NFR-08** | Graceful Failure Handling | Typed handling for NVIDIA `401`/`403`/`404`/`429`/`5xx`/timeouts and verifier exhaustion; never crash with raw tracebacks or leak API keys. |
| **NFR-09** | Modularity & Decoupling | Core logic in `src/medibrief/`; `app/streamlit_app.py` is a thin adapter; role models configurable purely via settings. |
| **NFR-10** | Accessibility & Responsiveness | Polished dark/light theme, keyboard input, responsive layout. |

---

## 8. Acceptance Criteria (Release 1 MVP)

1. **NVIDIA-NIM-Only Provider & Privacy Gate (`NFR-01`, `NFR-03`):** Live authentication (`GET /v1/models`), model discovery, model availability verification, structured-output compatibility (`response_format: json_schema`), error & rate-limit handling, secret redaction, **0 Ollama references/dependencies**, and **0 network requests** for `PRIVATE_REAL`/`CREDENTIALED`/tainted requests at both router and provider boundaries.
2. **Conversational UX (`FR-01`–`FR-03`, `FR-09`, `FR-15`):** Complete multi-turn chat, attachment preview, live status, inline citations, sidebar conversation persistence across restarts, and `hf_demo` upload lockout.
3. **Parsing & Extraction (`FR-04`–`FR-06`):** `>= 95%` exact match on native synthetic PDFs, `>= 90%` on degraded synthetic scans, field-level extraction `F1 >= 0.95`.
4. **Deterministic Accuracy (`FR-07`, `FR-12`):** `100%` lab-flag accuracy on correctly parsed rows, `100%` OCR mismatch detection, `0` invented reference ranges.
5. **Local RAG Quality (`FR-08`):** `Recall@3 >= 0.90` and `MRR >= 0.85` on the 100-query concept benchmark.
6. **Local Verification & Safety (`FR-13`, `FR-14`, `NFR-05`, `NFR-06`):** `0` numeric errors, `0` missed abnormal/critical findings, `0` clinical scope violations, mean FKGL `<= 8.0`, and verified Safe Fallback triggering.
