# Medibrief AI — Technical Requirements Document (TRD)

**Version:** 2.2 · **Status:** Active Specification (NVIDIA NIM Only — Revised Model Strategy Finalized)

**Foundation References:** [research_report.md](research_report.md) · [zero_cost_build_plan.md](zero_cost_build_plan.md) · [PRD.md](PRD.md) · [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) · [DECISION_LOG.md](DECISION_LOG.md)

---

## 1. Technical Overview & Engineering Principles

**Medibrief AI** is a modular Python 3.12 **Portfolio + Academic Research + Demonstration** prototype (`src/medibrief/`) implementing a **"Verify Before Show" medical document understanding architecture** that anyone can run without installing an LLM locally:
- **NVIDIA NIM** (`https://integrate.api.nvidia.com/v1`) via free developer access is the **sole LLM inference provider**, executing all permitted LLM operations (classification, structured extraction, reasoning & planning, explanation generation, optional cross-family synthetic judge) strictly for `SYNTHETIC` and `PUBLIC` datasets, with zero paid API dependencies and no paid production deployment claims.
- **No local LLM inference exists.** All local LLM runtimes, local model downloads, GPU LLM VRAM swapping, and dual-provider fallback paths are completely removed.
- **Local non-LLM supporting infrastructure** runs cleanly on the Windows laptop: Streamlit UI, `pypdfium2`/Docling/PaddleOCR, Presidio PII scrubbing, deterministic clinical rules (`pint`, printed ranges, `critical_values.yaml`), LOINC/`rapidfuzz`/`medspaCy`, Qdrant Local + `bm25s` + `MedCPT` embeddings/reranker, LangGraph orchestration, local `DeBERTa-v3` MNLI + rule verification, and local PostgreSQL 16.

### Six Binding Principles
1. **Deterministic Rules Own Checkable Facts (`P1`):** Pure Python owns unit normalization, printed reference-range comparison, critical alerts, and OCR flag cross-checks.
2. **Traceability End-to-End (`P2`):** `SourceSpan` coordinates and curated MedlinePlus/NCI source URLs back every claim.
3. **Concept-Anchored Hybrid Retrieval (`P3`):** Local `bm25s` + `MedCPT` + Qdrant Local + RRF + `MedCPT-Cross-Encoder` per medical concept.
4. **Plan, Then Write (`P4`):** Deterministic checklist + safety triggers precede explanation writing.
5. **Verify Before Showing (`P5`):** Six local automated checks (numbers, coverage, NLI faithfulness, certainty, clinical scope, readability) with bounded retries (`<= 2`) and deterministic Safe Fallback.
6. **Fail-Closed Single-Provider Privacy Boundary:** `SYNTHETIC` and `PUBLIC` only may call NVIDIA NIM; `PRIVATE_REAL` and `CREDENTIALED` are unconditionally rejected at both router (`Gate 1`) and provider (`Gate 2`) boundaries with zero outbound HTTP traffic, zero fallback, and zero cache/log bypass.

---

## 2. Laptop Resource Budget (No Local LLM Required)

Because NVIDIA NIM executes all LLM inference remotely, the Windows laptop (~16 GB RAM, Intel Core i5-13450HX, `D:` drive 220+ GB free) runs only lightweight non-LLM supporting components:

| Local Non-LLM Component | Execution Device | Approx. RAM | Lifecycle |
|---|---|---|---|
| Streamlit UI + LangGraph + PostgreSQL 16 (Docker `127.0.0.1`) | CPU | ~0.6 GB RAM | Resident while app is open (`shared_buffers=256MB`). |
| `pypdfium2` / `Docling` (TableFormer + RapidOCR) / `PaddleOCR` | CPU | ~0.8–1.5 GB RAM | Lazy-loaded on document upload; released after ingestion. |
| `Presidio` + `scispaCy` / `medspaCy` ConText | CPU | ~0.5–0.8 GB RAM | Resident for PII scrubbing and hedge detection. |
| `MedCPT-Query-Encoder` & `MedCPT-Cross-Encoder` + Qdrant Local + `bm25s` | CPU | ~0.9 GB RAM | Loaded on demand during concept-anchored RAG (`MedCPT-Article-Encoder` offline only). |
| `DeBERTa-v3` MNLI NLI Verifier | CPU | ~0.7–1.2 GB RAM | Loaded on demand during local verification gate. |
| **LLM Inference (All Permitted Roles)** | **NVIDIA NIM Remote API** | **0 GB local VRAM** | Remote HTTPS calls to `https://integrate.api.nvidia.com/v1` (`SYNTHETIC`/`PUBLIC` ONLY). |

---

## 3. Complete Technology Stack

| Layer | Technology | Cost / Terms | Role |
|---|---|---|---|
| **Language & Env** | Python **3.12** + **`uv`** | `$0` (PSF / Apache-2.0) | Isolated reproducible environment (`>=3.12,<3.13`), separate from host Python 3.14. |
| **LLM Provider (Sole)** | **NVIDIA NIM** (`https://integrate.api.nvidia.com/v1`) via `NvidiaNimProvider` (`httpx`) | NVIDIA API Free Developer Tier | OpenAI-compatible `/v1/models` live discovery, `/v1/chat/completions`, `response_format: json_schema`, configurable role models (`classification`, `extraction`, `writer`, `planning`, `judge`), Bearer `NVIDIA_API_KEY` (`SecretStr`), strict fail-closed privacy boundary. |
| **Router & Non-Private Cache** | `LLMRouter` + `PromptCache` (`diskcache`) | `$0` (MIT / Apache-2.0) | Gate 1 fail-closed privacy & taint check, role-based model dispatch, SHA-256 caching strictly limited to `SYNTHETIC` and `PUBLIC`. |
| **Chat Interface (MVP)** | **Streamlit** (`>= 1.43`) | `$0` (Apache-2.0) | Minimal ChatGPT-style conversational UI decoupled via `MedibriefService`. |
| **PDF & OCR Parsing** | `pypdfium2` -> `Docling` (TableFormer + RapidOCR) -> `PaddleOCR` | `$0` (Apache/BSD / MIT / Apache-2.0) | Local native PDF fast-path + layout-aware OCR preserving `(page_num, bbox)`. |
| **PII De-identification** | **Microsoft Presidio** | `$0` (MIT) | Local entity scrubbing with custom Medical Allowlist & Indian/US ID recognizers. |
| **Schema & Validation** | **Pydantic v2** + `pydantic-settings` | `$0` (MIT) | `ReportIR`, `LLMRequest`/`LLMResponse`, `VerificationResult`, `SecretStr` settings. |
| **Deterministic Rules** | `pint` + Python + `critical_values.yaml` | `$0` (BSD) | Unit conversion, printed reference ranges, critical alerts, OCR flag cross-check. |
| **Medical NLP & Codes** | `rapidfuzz`, `scispaCy`, `medspaCy` (ConText), LOINC CSV, UMLS/CHV | `$0` (OSS / Free Reg) | Lab alias standardization (`SGPT`->`ALT`, LOINC `1742-6`) and negation/hedging tags. |
| **Hybrid RAG & Vector DB** | **Qdrant Local Mode** + `bm25s` + **MedCPT** + **RRF** + **MedCPT Cross-Encoder** | `$0` (Apache-2.0 / MIT / NCBI) | Local concept-anchored retrieval over MedlinePlus XML/Connect, NCI Dictionary, CHV. |
| **Orchestration** | **LangGraph** | `$0` (MIT) | Two-phase state graph (Ingestion Subgraph + Multi-Turn Chat Subgraph) & `Plan -> Write -> Verify`. |
| **Verification** | Local `DeBERTa-v3` MNLI + Python rules + `textstat` | `$0` (MIT) | 6-stage automated local verification gate + deterministic Safe Fallback. |
| **Persistence** | **PostgreSQL 16** (Local Docker `127.0.0.1:5432`) + SQLAlchemy 2.0 + `psycopg` | `$0` (PostgreSQL / MIT) | Persistent conversations, messages, sanitized `ReportIR`, citations, verification audits (SQLite test adapter). |
| **Observability** | **Arize Phoenix** (optional, local `127.0.0.1:6006`) | `$0` (Elastic-2.0) | Local scrubbed trace inspection. |

---

## 4. NVIDIA NIM Provider Architecture (`src/medibrief/llm/`)

### 4.1 Verified NVIDIA NIM API Contract
- **Endpoint:** `https://integrate.api.nvidia.com/v1` (configurable via `NVIDIA_NIM_BASE_URL`).
- **Authentication:** `Authorization: Bearer <NVIDIA_API_KEY>` (`SecretStr`, never hardcoded or logged).
- **Dynamic Model Discovery:** `GET /v1/models` returns the live active catalog (`NvidiaNimProvider.list_models()` and `verify_model()`). Medibrief AI **never hardcodes unverified model IDs as defaults**.
- **Configurable Role Assignments (`ModelRole`, approved in `DEC-021` via `eval/model_strategy_bench.py`; zero silent cross-role fallback):**
  - `CLASSIFICATION` (`NVIDIA_CLASSIFICATION_MODEL`) — **Approved:** `nvidia/nemotron-3-ultra-550b-a55b` (`100.0%`, `3.2 s`, `696` tok; only tested model correctly classifying synthetic lab reports).
  - `EXTRACTION` (`NVIDIA_EXTRACTION_MODEL`) — **Approved:** `poolside/laguna-xs-2.1` (`100.0%`, `7.9 s`, `1,121` tok, non-thinking, `0` reasoning-truncation risk).
  - `PLANNING` (`NVIDIA_PLANNING_MODEL`) — **Approved:** `nvidia/nemotron-3-ultra-550b-a55b` (`100.0%`, `6.8 s`, `2,054` tok; frontier safety reasoning).
  - `WRITER` (`NVIDIA_WRITER_MODEL`) — **Approved:** `nvidia/nemotron-3-ultra-550b-a55b` (`100.0%` across 13 safety/citation/hedge checks, `9.6 s`, `2,813` tok, `FKGL ~7.97`, `482` words).
  - `JUDGE` (`NVIDIA_JUDGE_MODEL`) — **Unassigned (`None`)** until an approved external evaluation model is benchmarked and verified (`OQ-004`). Primary verification uses local deterministic rules + `DeBERTa-v3` MNLI.
- **Structured Outputs & Reasoning Headroom:** Uses standard OpenAI `response_format={"type": "json_schema", "json_schema": {"name": ..., "schema": ..., "strict": True}}` (plus configurable `json_object` and `prompt_only` modes) with strict Pydantic v2 validation (`StructuredOutputError` on malformed JSON or `finish_reason="length"` reasoning-token exhaustion). **Policy:** Reasoning models (`nvidia/nemotron-3-ultra-550b-a55b`) MUST be given `max_tokens >= 4096` for multi-row structured extraction and complex turn planning.
- **Free Developer Tier Pacing & Error Handling:** Governed by NVIDIA API Trial Terms (research/prototyping/demo only; ~40 RPM dynamic throttling; no free-tier limit increases; trial credit pool conserved via non-private `PromptCache`).
  - `401`/`403` -> `ProviderAuthError` (no retry, secrets redacted)
  - `404` -> `ProviderModelNotFoundError` (no retry; note live catalog entries can still return `404 Not found for account`)
  - `429` -> honors short `Retry-After <= 5s` conservatively within `nvidia_max_retries`, fails fast with `ProviderRateLimitError` on long cooldowns to prevent account lockout
  - `5xx`/timeout/connection -> bounded exponential backoff (`<= nvidia_max_retries`), then `ProviderUnavailableError`
- **Typography Compatibility Note (M4 `numbers.py`):** `nvidia/nemotron-3-ultra-550b-a55b` emits Unicode narrow no-break spaces (`\u202f`) and en-dashes (`\u2013`); Milestone 4's numeric verifier normalizes Unicode whitespace and dashes before value/unit verification.
- **No Fallback LLM Provider:** Errors propagate cleanly as typed `LLMProviderError` subclasses (upstream orchestration handles user-facing messaging or deterministic Safe Fallback).

### 4.2 Double-Gate Fail-Closed Privacy Enforcement
- **Gate 1 (`LLMRouter.validate_request_privacy()`):** Computes `effective_data_class` via strict taint propagation (`PRIVATE_REAL > CREDENTIALED > PUBLIC > SYNTHETIC`, plus `contains_private_context=True` -> `PRIVATE_REAL`) and invokes `assert_provider_allowed(ProviderName.NVIDIA_NIM, ...)` **before** any cache lookup or provider call.
- **Gate 2 (`NvidiaNimProvider.generate()`):** Independently re-runs `assert_provider_allowed()` as its very first instruction **before** accessing `NVIDIA_API_KEY`, serializing payloads, or opening any HTTP connection.
- **Zero Cache Bypass (`PromptCache`):** `PromptCache.is_cacheable()` returns `True` **strictly** for `SYNTHETIC` and `PUBLIC` (no private-caching toggle exists) and refuses any request with `contains_private_context=True`.

---

## 5. Data Models & Schemas

- **Pydantic v2 `ReportIR` (`src/medibrief/extract/schemas.py`):** Captures `document_id`, `data_class` (default `PRIVATE_REAL`), `report_type`, `ocr_engine_used`, `ocr_quality_score`, non-identifying `patient_age_years`/`patient_sex`, `lab_results: list[LabResult]`, `findings: list[ClinicalFinding]`, `impressions`, `recommendations`, `medications`, `warnings`, and `SourceSpan` coordinates.
- **PostgreSQL 16 (`127.0.0.1:5432`):** Tables `conversations`, `documents`, `report_ir_records`, `messages`, and `verification_audit` (tracking `provider_used='nvidia_nim'`, `model_used`, retry counts, 6-stage check booleans, `fkgl_score`, `latency_ms`).
- **Qdrant Local (`medibrief_kb_v1`, `./data/qdrant`):** `768`-dim Cosine vectors (`ncbi/MedCPT-Article-Encoder`) paired with `bm25s` (`./data/bm25`).

---

## 6. Environment Configuration Blueprint (`.env.example`)

```bash
MEDIBRIEF_ENV=local                         # local | eval | hf_demo
DEFAULT_DATA_CLASS=private_real             # Fail-closed default (prohibited from NVIDIA NIM)
ENABLE_NVIDIA_NIM=true

# NVIDIA NIM (ONLY LLM Provider — SYNTHETIC & PUBLIC datasets ONLY; free developer tier)
NVIDIA_API_KEY=                             # nvapi-... (NEVER commit)
NVIDIA_NIM_BASE_URL=https://integrate.api.nvidia.com/v1
# Approved live-verified role assignments (DEC-021; verify via medibrief.llm.discovery):
NVIDIA_CLASSIFICATION_MODEL=                # e.g., nvidia/nemotron-3-ultra-550b-a55b
NVIDIA_EXTRACTION_MODEL=                    # e.g., poolside/laguna-xs-2.1
NVIDIA_WRITER_MODEL=                        # e.g., nvidia/nemotron-3-ultra-550b-a55b
NVIDIA_PLANNING_MODEL=                      # e.g., nvidia/nemotron-3-ultra-550b-a55b
NVIDIA_JUDGE_MODEL=                         # Unassigned until a verified eval judge is benchmarked
NVIDIA_TIMEOUT_SECONDS=60
NVIDIA_MAX_RETRIES=2
NVIDIA_STRUCTURED_OUTPUT_MODE=json_schema
NVIDIA_VERIFY_MODEL_BEFORE_GENERATE=false

# Local Non-LLM Supporting Storage & PostgreSQL
DATA_DIR=./data
QDRANT_PATH=./data/qdrant
BM25_PATH=./data/bm25
CACHE_PATH=./data/cache
DATABASE_URL=postgresql+psycopg://medibrief:medibrief_local@127.0.0.1:5432/medibrief

HF_TOKEN=
UMLS_API_KEY=
PHOENIX_ENABLED=false
PHOENIX_ENDPOINT=http://127.0.0.1:6006
```

---

## 7. Target Repository Structure

```text
MediBrief AI/
├── app/
│   ├── streamlit_app.py              # Minimal ChatGPT-style UI (thin adapter)
│   └── ui_components.py              # Sidebar, attachment preview, citations, theme
├── src/medibrief/
│   ├── config.py                     # Pydantic Settings (NVIDIA NIM only, SecretStr)
│   ├── service.py                    # MedibriefService facade
│   ├── privacy/
│   │   ├── data_class.py             # DataClass, taint propagation, fail-closed NIM policy
│   │   ├── redaction.py              # Secret redaction filter for logs & exceptions
│   │   └── presidio_filter.py        # Local medical-allowlist Presidio PII scrubber
│   ├── llm/
│   │   ├── types.py                  # ProviderName(NVIDIA_NIM), ModelRole, LLMRequest/Response
│   │   ├── exceptions.py             # Typed NVIDIA NIM error hierarchy
│   │   ├── cache.py                  # Non-private PromptCache (SYNTHETIC & PUBLIC only)
│   │   ├── router.py                 # Single-provider LLMRouter (Gate 1 privacy guard)
│   │   ├── discovery.py              # Live GET /v1/models + synthetic structured-output probe CLI
│   │   └── providers/
│   │       ├── base.py               # BaseLLMProvider ABC
│   │       └── nvidia_nim.py         # Dedicated NvidiaNimProvider (Gate 2 privacy guard)
│   ├── ingest/                       # Local pypdfium2 -> Docling / PaddleOCR
│   ├── extract/                      # ReportIR schemas, classifier, NIM schema extractor
│   ├── rules/                        # Local pint units, printed ranges, critical_values.yaml
│   ├── terms/                        # Local LOINC, Indian aliases, UMLS/CHV, medspaCy ConText
│   ├── kb/                           # Local MedlinePlus, NCI, CHV KB builders
│   ├── retrieve/                     # Local bm25s + MedCPT + Qdrant Local + RRF + Reranker
│   ├── generate/                     # Intent, planner, NIM writer, deterministic Safe Fallback
│   ├── verify/                       # Local 6-stage Verify-Before-Show gate (DeBERTa-v3 + rules)
│   ├── storage/                      # Local PostgreSQL 16 ORM & repositories
│   └── pipeline.py                   # Two-phase LangGraph orchestrator
├── docker-compose.yml                # Local PostgreSQL 16 (127.0.0.1:5432)
├── data/                             # .gitignored
├── eval/                             # Synthetic lab generator, retrieval & ablation benchmarks
├── tests/                            # Unit, provider, privacy, invariant & integration tests
├── docs/                             # Specification & reference docs
├── .env.example
├── .python-version
├── LICENSES.md
├── pyproject.toml
└── README.md
```
