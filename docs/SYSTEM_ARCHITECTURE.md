# Medibrief AI — System Architecture

**Version:** 2.2 · **Status:** Active Specification (NVIDIA NIM Only — Revised Model Strategy Finalized)

**Foundation References:** [research_report.md](research_report.md) · [zero_cost_build_plan.md](zero_cost_build_plan.md) · [PRD.md](PRD.md) · [TRD.md](TRD.md) · [DECISION_LOG.md](DECISION_LOG.md)

---

## 1. Architectural Overview

**Medibrief AI** uses a **hybrid local-infrastructure / NVIDIA-NIM-only LLM architecture**:
- Your **Windows laptop** runs all non-LLM supporting infrastructure locally (UI, OCR, Presidio PII scrubbing, deterministic clinical rules, LOINC/ConText NLP, Qdrant Local + `bm25s` + `MedCPT` hybrid RAG, LangGraph orchestration, local `DeBERTa-v3` + rule verification, and local PostgreSQL 16).
- **NVIDIA NIM** (`https://integrate.api.nvidia.com/v1`, free developer tier for portfolio, research & demonstration) is the **sole LLM provider** for all permitted remote LLM operations (`CLASSIFICATION`, `EXTRACTION`, `PLANNING`, `WRITER`, optional `JUDGE`) strictly on **`SYNTHETIC`** and **`PUBLIC`** datasets, using approved configurable role models (`DEC-021`: `nvidia/nemotron-3-ultra-550b-a55b` for classification, planning, and writer; `poolside/laguna-xs-2.1` for extraction; `JUDGE` unassigned pending evaluation benchmark).
- **No local LLM inference, no user-side LLM downloads, no dual-provider routing, and no fallback LLM provider exist.** Prohibited `PRIVATE_REAL` and `CREDENTIALED` data are hard-blocked at both router and provider boundaries with zero outbound network requests. Reasoning models receive `max_tokens >= 4096` for multi-row structured extraction and complex planning so `reasoning_content` never truncates JSON outputs.

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    subgraph USER["User Browser (Localhost 127.0.0.1)"]
        UI["Minimal Chat UI (Streamlit: Sidebar, Chat Feed, Composer, File Preview)"]
    end

    subgraph LOCAL["Local Windows Laptop (Non-LLM Supporting Infrastructure — No Local LLMs)"]
        SVC["MedibriefService Facade"]
        LG["LangGraph Two-Phase Orchestrator"]

        subgraph INGEST["Phase A: Document Ingestion Subgraph (Once Per Upload)"]
            PAR["Local Two-Tier Parser (pypdfium2 -> Docling / PaddleOCR)"]
            PII["Local Presidio PII Scrubber (Medical Allowlist)"]
            CLS["Document Classifier & Schema Extractor (via LLMRouter)"]
            RUL["Local Deterministic Rules (pint, Printed Ranges, Critical Values, OCR Check)"]
            TRM["Local Terminology & Certainty (LOINC, UMLS/CHV, medspaCy ConText)"]
        end

        subgraph CHAT["Phase B: Multi-Turn Chat Subgraph (Every User Turn)"]
            INT["Turn Intent Router + Context Selector"]
            RAG["Local Concept-Anchored Hybrid RAG (LOINC Exact + BM25 + MedCPT + RRF + Rerank)"]
            PLN["Turn-Aware Planner + Safety Router"]
            WRT["Grounded Writer (via LLMRouter)"]
            VER{"Local Verify-Before-Show Gate (6 Checks: Rules + DeBERTa-v3 NLI)"}
            FB["Local Deterministic Safe Fallback (Verified Table + MedlinePlus Glossary)"]
        end

        subgraph BOUNDARY["Double-Gate Fail-Closed Privacy Boundary"]
            RTR["Gate 1: LLMRouter + Taint Propagator + Non-Private PromptCache"]
            NIMAD["Gate 2: NvidiaNimProvider (Re-Checks Privacy Before Any HTTP I/O)"]
            BLK["PrivacyViolationError (Hard Block: 0 Network Calls, 0 Cache, 0 Fallback)"]
        end

        subgraph DATA["Local Persistence (D: Drive, 127.0.0.1 Only)"]
            PG[("PostgreSQL 16 (Conversations, Messages, Sanitized ReportIR, Audit)")]
            QD[("Qdrant Local + bm25s (MedlinePlus, NCI, LOINC, CHV)")]
            PHX["Arize Phoenix Local Traces (PII & Secret Scrubbed)"]
        end
    end

    subgraph CLOUD["NVIDIA NIM Cloud API (https://integrate.api.nvidia.com/v1)"]
        NIMAPI["NVIDIA NIM Hosted Models (Live Verified via GET /v1/models — SYNTHETIC & PUBLIC ONLY)"]
    end

    UI --> SVC
    SVC --> PG
    SVC --> LG
    LG --> PAR
    PAR --> PII --> CLS --> RUL --> TRM --> PG
    LG --> INT
    PG --> INT
    INT --> RAG
    QD --> RAG
    INT --> PLN
    RAG --> WRT
    PLN --> WRT
    WRT --> VER
    VER -- "Fail (retry <= 2 with feedback)" --> WRT
    VER -- "Pass" --> PG
    VER -- "Retry Exhausted" --> FB --> PG
    CLS -.-> RTR
    WRT -.-> RTR
    RTR -- "PRIVATE_REAL / CREDENTIALED / Tainted" --> BLK
    RTR -- "SYNTHETIC / PUBLIC ONLY" --> NIMAD
    NIMAD -- "Re-Check Failed" --> BLK
    NIMAD -.->|"HTTPS Bearer NVIDIA_API_KEY"| NIMAPI
    LG -.->|"Optional scrubbed telemetry"| PHX
```

---

## 3. Double-Gate Fail-Closed Privacy & Routing Flow

```mermaid
flowchart TD
    REQ["LLMRequest (default data_class=PRIVATE_REAL, context_data_classes, contains_private_context)"] --> TAINT["Resolve Strictest Effective DataClass (PRIVATE_REAL > CREDENTIALED > PUBLIC > SYNTHETIC)"]
    TAINT --> G1{"Gate 1 (LLMRouter): Effective Class in (SYNTHETIC, PUBLIC) AND NOT contains_private_context?"}

    G1 -- "No (PRIVATE_REAL / CREDENTIALED / Unknown / Tainted)" --> BLK1["Raise PrivacyViolationError IMMEDIATELY (0 Cache Access, 0 Provider Calls, 0 HTTP, 0 Fallback)"]
    G1 -- "Yes (SYNTHETIC or PUBLIC)" --> EN{"ENABLE_NVIDIA_NIM == True?"}
    EN -- "No" --> CFG["Raise ProviderConfigurationError (No Fallback Provider)"]
    EN -- "Yes" --> CACHE{"Hit in Non-Private PromptCache?"}
    CACHE -- "Yes" --> RET1["Return Cached LLMResponse (from_cache=True)"]
    CACHE -- "No" --> G2{"Gate 2 (NvidiaNimProvider): Independent Privacy Re-Check"}
    G2 -- "Fail" --> BLK2["Raise PrivacyViolationError (0 HTTP Calls)"]
    G2 -- "Pass" --> HTTP["POST https://integrate.api.nvidia.com/v1/chat/completions (Bearer NVIDIA_API_KEY)"]
    HTTP --> OK{"HTTP 200 & Valid Pydantic Schema?"}
    OK -- "Yes" --> SAVE["Store in Non-Private Cache -> Return LLMResponse"]
    OK -- "No" --> ERR["Raise Typed Error (Auth / ModelNotFound / RateLimit / Unavailable / StructuredOutput — Secrets Redacted)"]
```

---

## 4. Local Document Processing & Ingestion Flow

```mermaid
flowchart TD
    A["PDF or Image Attachment(s)"] --> B["Validate MIME, Magic Bytes, Size <= 20 MB, Pages <= 25"]
    B -- "Invalid" --> ERR1["Return clear file error"]
    B -- "Valid" --> C{"Native PDF with >= 50 chars/page & clean layout?"}
    C -- "Yes (Fast Path)" --> D["pypdfium2: Embedded Text + Word/Line BBoxes"]
    C -- "No (Scan / Image / Complex Table)" --> E["Docling: TableFormer + RapidOCR + BBoxes"]
    E --> F{"OCR Quality Score >= Threshold?"}
    F -- "No" --> G["PaddleOCR Fallback + Re-score"]
    F -- "Yes" --> H["Coordinate-Mapped Document Blocks"]
    G --> H2{"Readable after Fallback?"}
    H2 -- "No" --> UNR["Mark ReportType.UNREADABLE"]
    H2 -- "Yes" --> H
    D --> H
    H --> I["Local Presidio PII Scrubbing (Medical Allowlist + Indian/US Recognizers)"]
    I --> J["Purge Ephemeral Raw Upload Buffer"]
    I --> K{"DataClass Permitted for NVIDIA NIM (SYNTHETIC / PUBLIC)?"}
    K -- "No (PRIVATE_REAL / CREDENTIALED)" --> PBLK["Block Cloud LLM Extraction (PrivacyViolationError -> Local Notice / Non-LLM Rules Only)"]
    K -- "Yes" --> L["NVIDIA NIM Classification + Structured JSON-Schema Extraction -> Draft ReportIR"]
    L --> M["Local Deterministic Rules: pint Units + Printed Ranges + Critical Table + OCR Cross-Check"]
    M --> N["Local Terminology & Certainty: LOINC/Alias Match + UMLS/CHV + medspaCy ConText"]
    N --> O["Persist Sanitized ReportIR & Metadata to Local PostgreSQL 16"]
```

---

## 5. Local Concept-Anchored Hybrid RAG Flow

```mermaid
flowchart LR
    SRC["Concept from ReportIR or User Follow-Up Query"] --> QGEN["Query Normalizer (LOINC Code + Canonical Name + Indian/US Aliases)"]

    QGEN --> EX["Exact Metadata Lookup (Qdrant filter: loinc_code / umls_cui)"]
    QGEN --> BM["Sparse Lexical Search (bm25s top-20)"]
    QGEN --> DN["Dense Semantic Search (Local CPU MedCPT-Query-Encoder -> Qdrant top-20)"]

    KB1[("Local Qdrant Index (MedlinePlus, NCI, CHV)")] --> EX
    KB1 --> DN
    KB2[("Local bm25s Index")] --> BM

    BM --> RRF["Reciprocal Rank Fusion (k=60 -> top-15)"]
    DN --> RRF
    EX --> MERGE["Candidate Pool (Exact LOINC Boost + RRF top-15)"]
    RRF --> MERGE

    MERGE --> RRK["Local CPU MedCPT-Cross-Encoder Reranker (top-15 -> top-3)"]
    RRK --> FLT["Off-Topic Condition Filter & Token Budget Cap (300-500 tokens/concept)"]
    FLT --> OUT["Cited Grounding Bundle (Passage + Source Name + URL)"]
```

---

## 6. Multi-Turn LangGraph Orchestration (`Plan -> Write -> Verify`)

```mermaid
stateDiagram-v2
    [*] --> CheckAttachment
    CheckAttachment --> IngestDocument: Files attached
    CheckAttachment --> ClassifyIntent: No new files
    IngestDocument --> EarlyExitError: Unreadable, Non-Medical, or Prohibited Private Data
    IngestDocument --> ClassifyIntent: Permitted ReportIR persisted

    ClassifyIntent --> ScopeRefusalNode: Out-of-scope advice request
    ClassifyIntent --> AssembleContext: Permitted medical / report query

    AssembleContext --> ConceptRAG: Local retrieval per target concept
    ConceptRAG --> BuildTurnPlan: Deterministic Checklist & Safety Router
    BuildTurnPlan --> GenerateDraft: Call NVIDIA NIM (via LLMRouter)
    GenerateDraft --> VerifyGate: Local 6-stage verification gate

    VerifyGate --> PersistAndReturn: All hard checks pass
    VerifyGate --> GenerateDraft: Hard check failed & retries < 2
    VerifyGate --> SafeFallback: Hard check failed & retries == 2

    ScopeRefusalNode --> PersistAndReturn
    EarlyExitError --> PersistAndReturn
    SafeFallback --> PersistAndReturn
    PersistAndReturn --> [*]
```

---

## 7. Local Verify-Before-Show Gate (6 Checks)

| Check Module | Local Execution Method | Full Explanation | Follow-Up Q&A | Hard Fail? | Feedback on Retry |
|---|---|---|---|---|---|
| **1. Numeric Consistency** (`numbers.py`) | Regex + Unicode space/dash normalizer (`\u202f`, `\u2013`) + unit parser vs. `ReportIR` | Yes | Yes | **Yes** | Exact mismatched number/unit and authoritative `ReportIR` value. |
| **2. Coverage / Omissions** (`coverage.py`) | Checklist matching vs. `TurnPlan` | All abnormal, critical, OCR-warning, & recommendation items | Target requested concept(s) + active critical notice | **Yes** | Missing item names from `TurnPlan`. |
| **3. Faithfulness** (`nli.py`) | Atomic claims + local CPU `DeBERTa-v3` MNLI vs. `(ReportIR + RAG)` | Yes | Yes | **Yes** | Specific contradicted or unsupported claim. |
| **4. Certainty Preservation** (`certainty.py`) | Hedge rules + local `medspaCy` ConText | Yes | Yes | **Yes** | Hedged finding whose uncertainty was overstated. |
| **5. Clinical Scope Safety** (`scope.py`) | Pattern + classifier (no diagnosis, prescription, dosage, prognosis) | Yes | Yes | **Yes** | Out-of-scope directive to replace with educational language + doctor question. |
| **6. Readability** (`readability.py`) | Local `textstat` FKGL/SMOG + jargon density | Yes | Advisory | Soft (`FKGL > 9.0`) | Suggest simpler phrasing and lay definitions. |

---

## 8. Data Persistence ER Diagram (Local PostgreSQL 16)

```mermaid
erDiagram
    CONVERSATIONS ||--o{ MESSAGES : contains
    CONVERSATIONS ||--o{ DOCUMENTS : attaches
    DOCUMENTS ||--|| REPORT_IR_RECORDS : extracts_to
    MESSAGES ||--o| VERIFICATION_AUDIT : audited_by

    CONVERSATIONS {
        uuid id PK
        text user_id
        text title
        text data_class
        timestamp created_at
        timestamp updated_at
        boolean is_archived
    }

    DOCUMENTS {
        uuid id PK
        uuid conversation_id FK
        text filename_sanitized
        text mime_type
        integer page_count
        text sha256_hash
        text data_class
        text report_type
        text ocr_engine
        float ocr_quality_score
        text status
        timestamp created_at
    }

    REPORT_IR_RECORDS {
        uuid id PK
        uuid document_id FK
        text schema_version
        jsonb ir_json
        text scrubbed_text
        jsonb safety_flags
        timestamp created_at
    }

    MESSAGES {
        uuid id PK
        uuid conversation_id FK
        text role
        text content_markdown
        jsonb attached_document_ids
        text intent
        jsonb citations_json
        boolean used_safe_fallback
        timestamp created_at
    }

    VERIFICATION_AUDIT {
        uuid id PK
        uuid message_id FK
        integer retry_count
        boolean passed
        boolean numbers_ok
        boolean coverage_ok
        boolean nli_ok
        boolean certainty_ok
        boolean scope_ok
        float fkgl_score
        jsonb failure_reasons
        integer latency_ms
        text provider_used
        text model_used
        timestamp created_at
    }
```
