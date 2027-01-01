# Medibrief AI

**Understand your medical report. Verify every explanation.**

A **Portfolio + Academic Research + Demonstration** prototype that converts complex synthetic and openly licensed medical reports into simple, verifiable, patient-friendly explanations using **NVIDIA NIM** (free developer access, zero local LLM installation required, zero paid API dependencies) alongside local deterministic document processing, medical validation, concept-anchored RAG, and six-stage automated verification.

> [!IMPORTANT]
> **Research & Demonstration Prototype — Not Medical Advice / Not a Paid Production Service**
>
> Medibrief AI explains medical reports in plain language to help readers understand report language and prepare informed questions for healthcare providers. It **never** diagnoses conditions, predicts prognosis, prescribes medication, or recommends treatment changes. Hosted free-tier NVIDIA NIM calls are governed by the **NVIDIA API Trial Terms** (exploration, academic research, and demonstrations only — **no commercial or production use**, **no HIPAA/DPA/ZDR**), so real patient (`PRIVATE_REAL`) and `CREDENTIALED` reports are permanently hard-blocked from NVIDIA endpoints.

---

## Core Architecture & Provider Decision (NVIDIA NIM Only)

Medibrief AI enforces **Verify Before Show** on a clean **single-provider NVIDIA NIM LLM architecture** paired with local non-LLM supporting infrastructure (no local LLM runtime required on your laptop):

| Data Classification | NVIDIA NIM Policy (`https://integrate.api.nvidia.com/v1`) | Enforcement Behavior |
|---|---|---|
| **`SYNTHETIC`** *(generated ground-truth reports)* | **Permitted** | Routed to live-verified NVIDIA NIM models via `LLMRouter` + `NvidiaNimProvider` |
| **`PUBLIC`** *(Open-i, BioLaySumm open track, PLABA)* | **Permitted** *(verify dataset licence)* | Routed to live-verified NVIDIA NIM models via `LLMRouter` + `NvidiaNimProvider` |
| **`CREDENTIALED`** *(e.g., MIMIC-IV-Note)* | **PROHIBITED (HARD BLOCKED)** | Rejected with `PrivacyViolationError` at **both** router & provider boundaries; **0 network calls**, no fallback |
| **`PRIVATE_REAL`** *(default for all uploads)* | **PROHIBITED (HARD BLOCKED)** | Rejected with `PrivacyViolationError` at **both** router & provider boundaries; **0 network calls**, no fallback |

```mermaid
flowchart LR
    UI["Chat UI (Streamlit)"] --> SVC["LangGraph Two-Phase Orchestrator"]
    SVC --> ING["Local Ingestion: OCR -> Presidio PII -> Deterministic Rules & LOINC"]
    ING --> PG[("Local PostgreSQL 16 (Conversations & Sanitized ReportIR)")]
    SVC --> RAG["Local Concept-Anchored RAG (BM25 + MedCPT + RRF + Reranker)"]
    QD[("Local Qdrant KB (MedlinePlus, NCI, CHV)")] --> RAG
    PG --> RTR["LLMRouter (Gate 1: Fail-Closed Privacy Guard)"]
    RAG --> RTR
    RTR -- "PRIVATE_REAL / CREDENTIALED" --> BLK["HARD BLOCKED (PrivacyViolationError, 0 Network Calls)"]
    RTR -- "SYNTHETIC / PUBLIC ONLY" --> NIM["NvidiaNimProvider (Gate 2) -> integrate.api.nvidia.com/v1"]
    NIM --> VER{"Local Verify-Before-Show Gate (6 Checks)"}
    VER -- "Pass" --> UI
    VER -- "Fail x2" --> FB["Deterministic Safe Fallback (Table + MedlinePlus Glossary)"] --> UI
```

---

## Verified Configurable Model Strategy (`DEC-021`)

Model assignments are **never hardcoded** in `src/medibrief/config.py`; configure them via `.env` after verifying live access with `medibrief.llm.discovery`. Based on our 4-task synthetic medical benchmark (`eval/model_strategy_bench.py`, `DataClass.SYNTHETIC`):

| Role | `.env` Variable | Approved Model | Measured Synthetic Result |
|---|---|---|---|
| **Classification** | `NVIDIA_CLASSIFICATION_MODEL` | **`nvidia/nemotron-3-ultra-550b-a55b`** | **`100.0%`** (`3.2 s`, `696` tok — only tested model classifying the lab report accurately) |
| **Extraction** | `NVIDIA_EXTRACTION_MODEL` | **`poolside/laguna-xs-2.1`** | **`100.0%`** (`7.9 s`, `1,121` tok, non-thinking, `0` reasoning-truncation risk) |
| **Planning** | `NVIDIA_PLANNING_MODEL` | **`nvidia/nemotron-3-ultra-550b-a55b`** | **`100.0%`** (`6.8 s`, `2,054` tok, frontier safety reasoning) |
| **Writer (Explanation)** | `NVIDIA_WRITER_MODEL` | **`nvidia/nemotron-3-ultra-550b-a55b`** | **`100.0%`** across 13 checks (`9.6 s`, `2,813` tok, `FKGL ~7.97`, `482` words) |
| **Judge (Synthetic Eval)** | `NVIDIA_JUDGE_MODEL` | **Unassigned** *(pending benchmark)* | Intentionally unassigned until an approved external evaluation model is benchmarked & verified (local deterministic + `DeBERTa-v3` verifiers remain primary) |

---

## Core Stack

| Layer | Technology | Execution Location |
|---|---|---|
| **Runtime & Packaging** | Python 3.12 + `uv` (`src/medibrief/`) | Local Windows laptop |
| **User Interface** | Streamlit (minimal dark/light chat layout, sidebar history, file preview) | Local (`127.0.0.1`) |
| **LLM Inference (Sole Provider)** | **NVIDIA NIM** (`https://integrate.api.nvidia.com/v1`, `Authorization: Bearer NVIDIA_API_KEY`, live `GET /v1/models` discovery, OpenAI `response_format: json_schema`) | **NVIDIA Cloud NIM** (`SYNTHETIC` & `PUBLIC` ONLY) |
| **LLM Tasks Handled by NVIDIA NIM** | Document classification, structured extraction, reasoning & planning, patient-friendly explanation generation, optional synthetic judge | **NVIDIA Cloud NIM** (configurable per role, verified against `/v1/models`) |
| **Document Processing & OCR** | `pypdfium2` fast path -> `Docling` (TableFormer + RapidOCR) -> `PaddleOCR` fallback | Local CPU |
| **Privacy & Safety** | Fail-closed `DataClass` & taint guard (router + provider double gate), Microsoft Presidio (medical allowlist), `SAFE-01`–`SAFE-08` invariants, secret redaction | Local CPU |
| **Structured IR & Medical Rules** | Pydantic v2 (`ReportIR`) + `pint` + printed-range parser + `critical_values.yaml` + LOINC/`rapidfuzz`/`medspaCy` | Local CPU |
| **Hybrid RAG & Vector DB** | Qdrant Local Mode + `bm25s` + `MedCPT` embeddings & cross-encoder + Reciprocal Rank Fusion (RRF) | Local CPU + `D:` disk |
| **Orchestration & Verification** | LangGraph (`Plan -> Write -> Verify`) + local `DeBERTa-v3` MNLI + deterministic validators + `textstat` | Local CPU |
| **App Persistence** | Local PostgreSQL 16 via Docker (`127.0.0.1:5432`, volume on `D:`; SQLite test adapter) | Local Docker |

---

## Setup & Development Commands (Windows PowerShell)

No local LLM runtime is required on your Windows laptop.

```powershell
# 1. Create isolated Python 3.12 environment with uv
uv python install 3.12
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1

# 2. Install base + dev + local ingestion/OCR/Presidio + rules/NLP + RAG + storage + orchestration
uv sync --extra dev --extra ingest --extra rules --extra rag --extra storage --extra orchestration

# 3. Configure environment locally (NEVER commit .env!)
Copy-Item .env.example .env
# Add NVIDIA_API_KEY (nvapi-...) in .env

# 4. Discover live NVIDIA NIM models, probe structured output, or run the synthetic model benchmark
uv run python -m medibrief.llm.discovery
uv run python -m medibrief.llm.discovery --filter nemotron-3-ultra --probe-structured nvidia/nemotron-3-ultra-550b-a55b
uv run python -u eval/model_strategy_bench.py

# 5. Start local PostgreSQL 16 (loopback 127.0.0.1:5432 only)
docker compose up -d postgres

# 6. Build local trusted medical KB (MedlinePlus, NCI, CHV) & run M3/M4 benchmarks
uv run python -m medibrief.kb.builder --out ./data/kb
uv run python -m eval.retrieval_bench
uv run python -m eval.m4_pipeline_bench

# 7. Generate synthetic US/Indian lab corpus (optional) & run automated verification suites
uv run python -m eval.synthetic_gen --out ./data/synthetic --pairs 2
uv run pytest -v
uv run ruff check src tests eval
uv run mypy src tests eval
```

---

## Implementation Status

| Milestone | Scope | Status |
|---|---|---|
| **M0** | Repo structure, Python 3.12 `uv` env, **NVIDIA-NIM-only** `NvidiaNimProvider` & `LLMRouter`, double-gate fail-closed `DataClass` & taint guard, secret redaction, non-private prompt cache, live `/v1/models` discovery CLI, multi-model synthetic medical benchmark (`eval/model_strategy_bench.py`), finalized Model & Deployment Strategy (`DEC-021`), Postgres Docker config, automated & live NIM verification | **Complete & Verified** |
| **M1** | Synthetic US/Indian lab generator (`eval/synthetic_gen.py`), two-tier PDF/OCR ingestion (`pypdfium2`, Docling TableFormer + RapidOCR, PaddleOCR fallback), medical-allowlist Presidio PII scrubber (`src/medibrief/privacy/presidio_filter.py`) | **Complete & Verified (`QG-1` Passed)** |
| **M2** | Pydantic `ReportIR`, NVIDIA NIM classification (`nemotron-3-ultra`) & structured extraction (`laguna-xs-2.1`) for `SYNTHETIC`/`PUBLIC`, bbox provenance, deterministic lab rules (`pint`, printed ranges, `critical_values.yaml`, OCR cross-check), LOINC/Indian aliases (`rapidfuzz`), `medspaCy` ConText hedging/negation | **Complete & Verified (`QG-2` Passed)** |
| **M3** | Trusted local KB (MedlinePlus Connect + Topics XML, NCI Dictionary, CHV), Qdrant Local + `bm25s` + CPU `MedCPT` + RRF + selective `MedCPT-Cross-Encoder`, evidence staleness/conflict auditing, 100-query benchmark (`eval/results/m3_retrieval_benchmark.json`) | **Complete & Verified (`QG-3` Passed)** |
| **M4** | Default `hybrid_rrf` + selective reranking, turn intent router, deterministic Planner & Safety Router, NVIDIA NIM Grounded Writer, 6-stage local Verify-Before-Show gate (CPU `DeBERTa-v3` MNLI + rules), deterministic `SAFE-08` Fallback, LangGraph `StateGraph`, SQLAlchemy persistence, zero-egress & synthetic integration benchmarks (`eval/results/m4_pipeline_benchmark.json`) | **Complete & Verified (DeBERTa-v3 16-case `1.00` contradiction recall/precision; `0` delivered numeric/scope/coverage errors; `0` egress on private data; awaiting sign-off for M5)** |
| **M5** | Streamlit conversational UI, `B1`–`S4` ablation evaluation, synthetic-only public demo safeguards | Pending |
| **M6** | Radiology, pathology, discharge summaries, clinical notes, Hindi support, research evaluation | Pending |

---

## Documentation Navigation

### Core Medibrief AI Specifications

| Document | Contents |
|---|---|
| **[docs/PRD.md](docs/PRD.md)** | Product vision, personas, conversational UI/UX requirements, 7 user journeys, functional & non-functional requirements (`FR-01`–`FR-15`, `NFR-01`–`NFR-10`), and MVP acceptance criteria. |
| **[docs/TRD.md](docs/TRD.md)** | Laptop supporting-infrastructure footprint, NVIDIA-NIM-only LLM stack, module specs (`src/medibrief/`), Pydantic v2 `ReportIR`, PostgreSQL & Qdrant schemas, and repository layout. |
| **[docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md)** | End-to-end architecture, double-gate NVIDIA NIM privacy boundary, local ingestion & RAG flows, LangGraph orchestration, 6-stage verify-before-show gate, and ER diagram. |
| **[docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)** | Incremental milestone roadmap (`M0`–`M6`), dependencies, deliverables, risk register, and milestone exit criteria. |
| **[docs/SECURITY_AND_PRIVACY.md](docs/SECURITY_AND_PRIVACY.md)** | Threat model, `DataClass` & taint propagation policy, zero-network-call enforcement for `PRIVATE_REAL`/`CREDENTIALED`, medical-allowlist Presidio PII, `SAFE-01`–`SAFE-08` invariants, secret redaction, and compliance posture. |
| **[docs/TESTING_AND_EVALUATION.md](docs/TESTING_AND_EVALUATION.md)** | Unit/integration tests, NVIDIA NIM auth/discovery/structured-output/rate-limit tests, zero-egress tests, architecture invariant checks, 100-query retrieval benchmark, `SWOR` & certainty metrics, `B0`–`S5` ablation protocol, and quality gates. |
| **[docs/DECISION_LOG.md](docs/DECISION_LOG.md)** | Explicit NVIDIA-NIM-only decision (`DEC-020`), finalized Model & Deployment Strategy & benchmark results (`DEC-021`), confirmed decisions, explicit assumptions, rejected alternatives, and open questions. |

### Reference Research & Baseline Documents (Read-Only Historical Foundations)

| Document | Contents |
|---|---|
| **[docs/research_report.md](docs/research_report.md)** | Literature review, research gaps (`G1`–`G7`), five design principles (`P1`–`P5`), hypotheses (`H1`–`H5`), and academic evaluation bibliography. |
| **[docs/zero_cost_build_plan.md](docs/zero_cost_build_plan.md)** | Initial hardware audit, `$0` non-LLM tool catalog, and lab-first roadmap *(note: local LLM sections are superseded by `DEC-020`: NVIDIA NIM only)*. |
