# Medibrief AI — Implementation Plan

**Version:** 2.2 · **Status:** Active Execution Plan (NVIDIA NIM Only — Revised Model Strategy Finalized)

**Foundation References:** [research_report.md](research_report.md) · [zero_cost_build_plan.md](zero_cost_build_plan.md) · [PRD.md](PRD.md) · [TRD.md](TRD.md) · [TESTING_AND_EVALUATION.md](TESTING_AND_EVALUATION.md) · [DECISION_LOG.md](DECISION_LOG.md)

---

## 1. Delivery Strategy

**Medibrief AI** is built incrementally, layer by layer, as a **Portfolio + Academic Research + Demonstration** prototype on an **NVIDIA-NIM-only cloud LLM architecture** (free developer access, zero paid API dependencies, zero local LLM downloads, no paid production deployment claims) paired with local non-LLM supporting infrastructure (OCR, deterministic rules, Presidio PII scrubbing, concept-anchored hybrid RAG, 6-stage local verification, and local PostgreSQL 16).

### Core Execution Rules
1. **Official Naming:** `Medibrief AI` (`src/medibrief/`, `MEDIBRIEF_*`) everywhere.
2. **NVIDIA NIM Only (No Local LLMs / No Dual-Provider Architecture):** All permitted LLM tasks (`CLASSIFICATION`, `EXTRACTION`, `PLANNING`, `WRITER`, `JUDGE`) execute through NVIDIA NIM (`https://integrate.api.nvidia.com/v1`) with configurable role models verified empirically via `medibrief.llm.discovery` and `eval/model_strategy_bench.py` (`DEC-021`).
3. **Strict Fail-Closed Privacy:** `SYNTHETIC` and `PUBLIC` only may call NVIDIA NIM; `PRIVATE_REAL` and `CREDENTIALED` are unconditionally rejected at both router and provider boundaries with zero network calls, zero fallback, and zero cache/log bypass.
4. **Milestone Gate Discipline:** Do not begin Milestone 1 until Milestone 0 and the documented Model & Deployment Strategy (`DEC-021`) are verified and approved.

---

## 2. Milestone Roadmap

```mermaid
flowchart LR
    M0["M0: NVIDIA-NIM-Only Provider, Fail-Closed Privacy, Discovery & Tests"] --> M1["M1: Synthetic Labs, Local OCR & Medical-Safe PII"]
    M1 --> M2["M2: ReportIR, NIM Structured Extraction, Local Rules & LOINC"]
    M2 --> M3["M3: Local Trusted KB & Concept-Anchored Hybrid RAG"]
    M3 --> M4["M4: LangGraph Plan->Write->Verify, 6-Stage Verifier & PostgreSQL"]
    M4 --> M5["M5: Streamlit Chat UI, Ablation Eval & MVP Gate"]
    M5 --> M6["M6: Synthetic/Public Radiology, Pathology, Discharge, Hindi & Research"]
```

| Milestone | Focus | Primary Deliverables | Status |
|---|---|---|---|
| **M0** | Project structure, Python 3.12 `uv` env, **NVIDIA-NIM-only** `NvidiaNimProvider` & `LLMRouter`, double-gate fail-closed `DataClass` & taint guard, secret redaction, non-private cache, live `/v1/models` discovery + multi-model synthetic benchmark (`eval/model_strategy_bench.py`), revised Model & Deployment Strategy (`DEC-021`), Postgres Docker compose, regression & invariant tests | `pyproject.toml`, `src/medibrief/config.py`, `privacy/`, `llm/`, `eval/model_strategy_bench.py`, `docker-compose.yml`, `tests/test_*`, `docs/DECISION_LOG.md` (`DEC-021`) | **Complete & Verified** |
| **M1** | Synthetic US + Indian lab PDF/scan generator, local two-tier PDF/OCR ingestion (`pypdfium2`, Docling TableFormer + RapidOCR, PaddleOCR fallback), medical-allowlist Presidio PII scrubber | `eval/synthetic_gen.py`, `src/medibrief/ingest/`, `src/medibrief/privacy/presidio_filter.py`, `tests/test_synthetic_gen.py`, `tests/test_ingest.py`, `tests/test_presidio.py` | **Complete & Verified (`QG-1` Passed)** |
| **M2** | Pydantic `ReportIR`, NVIDIA NIM classification (`nemotron-3-ultra`) & JSON-schema extraction (`laguna-xs-2.1`) for `SYNTHETIC`/`PUBLIC`, bbox provenance, local `pint` unit & printed-range rules, `critical_values.yaml`, OCR cross-check, LOINC/Indian aliases (`rapidfuzz`), `medspaCy` ConText hedging/negation | `src/medibrief/extract/`, `src/medibrief/rules/`, `src/medibrief/terms/`, `tests/test_rules.py`, `tests/test_terms.py`, `tests/test_extract.py` | **Complete & Verified (`QG-2` Passed)** |
| **M3** | Local trusted KB ingestion (MedlinePlus Connect + Topics XML, NCI Dictionary, CHV), local `MedCPT` + `bm25s` + Qdrant Local + RRF + selective `MedCPT-Cross-Encoder` reranker + evidence auditing | `src/medibrief/kb/`, `src/medibrief/retrieve/`, `eval/retrieval_bench.py`, `eval/results/m3_retrieval_benchmark.json`, `tests/test_kb.py`, `tests/test_retrieve.py` | **Complete & Verified (`QG-3` Passed)** |
| **M4** | Selective `hybrid_rrf` retrieval default, turn intent router, deterministic Planner & Safety Router, NVIDIA NIM Grounded Writer, 6-stage local Verify-Before-Show gate (local CPU `DeBERTa-v3` MNLI + rules), deterministic Safe Fallback, LangGraph `StateGraph`, SQLAlchemy persistence, zero-egress & synthetic integration benchmarks | `src/medibrief/generate/`, `src/medibrief/verify/`, `src/medibrief/storage/`, `src/medibrief/pipeline.py`, `src/medibrief/service.py`, `eval/m4_pipeline_bench.py`, `eval/results/m4_pipeline_benchmark.json`, `tests/test_verifier.py`, `tests/test_storage.py`, `tests/test_multiturn.py`, `tests/test_zero_egress.py` | **Complete & Verified (Awaiting Sign-Off for M5)** |
| **M5** | Minimal ChatGPT-style Streamlit UI, `B1`–`S4` ablation evaluation across live-verified NVIDIA NIM models, `hf_demo` upload lockout | `app/streamlit_app.py`, `eval/run_eval.py`, ablation report, MVP acceptance verification | Pending |
| **M6** | Public/synthetic Radiology (`Open-i`, `BioLaySumm`), Pathology, Discharge Summaries, Hindi support, blinded clinician PEMAT study | Multi-report Medibrief AI + research evaluation artifacts *(credentialed datasets remain blocked from NIM)* | Pending |

---

## 3. Detailed Milestone Breakdown

### Milestone 0 — NVIDIA-NIM-Only Provider Core, Privacy Gates & Live Verification (Complete & Verified)

**Tasks:**
1. **Clean NVIDIA-NIM-Only Codebase:** Remove all local LLM adapters, configs, dependencies, GPU swapping, and dual-provider fallback code.
2. **Double-Gate Fail-Closed Privacy:** Enforce `assert_provider_allowed(ProviderName.NVIDIA_NIM, ...)` at both `LLMRouter` (Gate 1) and `NvidiaNimProvider` (Gate 2) with strict taint propagation and zero cache bypass.
3. **NVIDIA NIM Capabilities:** OpenAI-compatible `https://integrate.api.nvidia.com/v1` client with Bearer `NVIDIA_API_KEY` (`SecretStr`), dynamic `GET /v1/models` catalog discovery, `verify_model()`, OpenAI `response_format: json_schema`, configurable role models (`classification`, `extraction`, `writer`, `planning`, `judge`), secret redaction, and polite `429`/`5xx` handling.
4. **Automated & Live Verification (`QG-0`):**
   - Pass all unit tests (`pytest`), lint (`ruff`), type checks (`mypy`), and architecture invariant tests confirming zero Ollama references/dependencies.
   - Run live `uv run python -m medibrief.llm.discovery` (authentication + `/v1/models` catalog) and `--probe-structured <verified-model-id>` on strictly `SYNTHETIC` inputs.
5. **Live Multi-Model Benchmark & Model Strategy (`DEC-021`):** Audited live account accessibility across 20 catalog models, ran a 4-task synthetic medical benchmark (`eval/model_strategy_bench.py`), verified NVIDIA API Trial Terms & limits, and finalized approved configurable role assignments (`nvidia/nemotron-3-ultra-550b-a55b` for classification/planning/writer, `poolside/laguna-xs-2.1` for extraction; `NVIDIA_JUDGE_MODEL` unassigned pending evaluation benchmark).

### Milestone 1 — Synthetic US/Indian Labs, Local Two-Tier OCR & Medical-Allowlist PII (Complete & Verified)

**Delivered & Verified (`QG-1`):**
1. **Synthetic US & Indian Medical/Lab Report Generator (`eval/synthetic_gen.py`):** Generates strictly `DataClass.SYNTHETIC` US (Quest-style) and Indian (Dr. Lal PathLabs-style) multi-panel lab reports with ground-truth JSON, native digital PDFs (`reportlab`), degraded scanned PDFs/PNGs/JPEGs (`pypdfium2` + Pillow rotation/blur/JPEG compression), blank unreadable fixtures, and a 50-term medical allowlist benchmark.
2. **Two-Tier Local PDF & OCR Ingestion (`src/medibrief/ingest/`):** Magic-byte MIME/size (`<= 20 MB`)/page (`<= 25`) validation, `hf_demo` upload lockout, guaranteed ephemeral raw-upload purging in `finally:`, Tier 1 `pypdfium2` native fast path (`100.0%` token match on US & Indian native PDFs), Tier 2A `Docling` TableFormer + RapidOCR ONNX (`100.0%` token match + `9x5` table grid reconstruction on rotated/blurred scans), and Tier 2B `PaddleOCR` (`PP-OCRv5_mobile`, `enable_mkldnn=False`, `100.0%` token match on degraded scans).
3. **Medical-Allowlist Presidio PII Scrubber (`src/medibrief/privacy/presidio_filter.py`):** Local CPU Presidio + custom US/Indian clinical recognizers (`IN_AADHAAR`, `IN_PAN`, `IN_ABHA`, `IN_PHONE`, `US_SSN`, `MRN`/`UHID`, `LAB_ACCESSION_ID`, `DATE_OF_BIRTH`, `EMAIL_ADDRESS`, patient/physician names, addresses) achieving `100.0%` synthetic PII recall, `0/50` false redactions across `MEDICAL_ALLOWLIST_50`, safe non-identifying age/sex extraction, and strict fail-closed `DataClass` non-downgrade.

### Milestone 2 — ReportIR, NIM Structured Extraction, Local Rules, LOINC & medspaCy ConText (Complete & Verified)

**Delivered & Verified (`QG-2`):**
1. **Pydantic v2 `ReportIR` & BBox Provenance (`src/medibrief/extract/`):** Strict `ReportIR`, `LabResult`, `ClinicalFinding`, `SourceSpan` (page_num + normalized `BBox`), `SafetyFlags`, OCR warnings, model provenance, and fail-closed `DataClass.PRIVATE_REAL` default.
2. **NVIDIA NIM Classification & Structured Extraction (`classifier.py`, `extractor.py`):** Document classification (`ModelRole.CLASSIFICATION` -> `nvidia/nemotron-3-ultra-550b-a55b`) and OpenAI `json_schema` extraction (`ModelRole.EXTRACTION` -> `poolside/laguna-xs-2.1`) strictly for `SYNTHETIC`/`PUBLIC` data, with zero silent cross-role fallback (`config.py`), zero network calls for `PRIVATE_REAL`/`CREDENTIALED`, and live synthetic integration verification (`64/64 = 100.0%` field accuracy across US & Indian synthetic PDFs, `16/16` LOINC & BBox provenance).
3. **Deterministic Clinical Rules & Terminology (`src/medibrief/rules/`, `src/medibrief/terms/`):** `pint` + analyte molar-mass unit conversions, printed reference-range parser (`NO_REFERENCE_RANGE`, `STRATIFIED_AMBIGUOUS`, intervals, one-sided bounds, comparators, qualitative), YAML critical thresholds (`critical_values.yaml`), OCR flag mismatch cross-check (`SAFE-07`), 46-entry US/Indian LOINC registry + `rapidfuzz`, and local `medspaCy` ConText hedging/negation preservation (`SAFE-03`).

### Milestone 3 — Local Trusted Medical KB & Concept-Anchored Hybrid RAG (Complete & Verified)

**Delivered & Verified (`QG-3`):**
1. **Local Trusted Medical KB Ingestion (`src/medibrief/kb/`):** Reproducible local ingestors (`medlineplus.py`, `nci.py`, `chv.py`, `chunker.py`, `builder.py`) building a `217`-document / `636`-chunk local corpus in `.gitignored` `./data/kb/` (`49` MedlinePlus Connect LOINC pages / `308` chunks, `89` MedlinePlus Health Topics XML / `249` chunks, `56` NCI Dictionary of Cancer Terms / `56` chunks, and `23` open CHV-aligned consumer-clinical entries / `23` chunks, plus an optional local loader for registered UMLS CHV TSV flatfiles). Every chunk preserves stable `doc_id`, `chunk_id`, `source_id`, title, publisher, canonical URL, honest publication/update date (never fabricated when absent), license notice, and `is_educational_only=True`.
2. **Local Concept-Anchored Hybrid Retrieval & Evidence Auditing (`src/medibrief/retrieve/`):** Embedded Qdrant Local (`./data/qdrant`, `medibrief_kb_v1`, 768-dim Cosine, refusing remote `http://`/`https://`/`grpc://` URLs with `LocalRetrievalPrivacyError`), local `bm25s` lexical index (`./data/bm25`), local CPU `ncbi/MedCPT-Article-Encoder` & `MedCPT-Query-Encoder`, exact LOINC/CUI metadata lookup + `LoincRegistry.extract_from_query()` US/Indian alias normalization, Reciprocal Rank Fusion (`k=60`), local CPU `ncbi/MedCPT-Cross-Encoder` blended reranking, and deterministic `evidence_audit.py` flagging `MISSING`, `LOW_CONFIDENCE`, `OUTDATED`, and `CONFLICTING` evidence while enforcing `cannot_override_report_facts=True` and `evidence_scope="general_educational"`.
3. **100-Query Retrieval Benchmark (`eval/retrieval_bench.py`, preserved at `eval/results/m3_retrieval_benchmark.json`):** Measured across 100 queries (20 each: `us_lab`, `indian_alias`, `lay_chv`, `nci_terminology`, `clinical_condition`) on local CPU:
   - `bm25`: `R@1=0.8900`, `R@3=1.0000`, `MRR=0.9417` (`0.9 ms`)
   - `dense` (`MedCPT` only): `R@1=0.9200`, `R@3=0.9900`, `MRR=0.9558` (`19.5 ms`)
   - `hybrid_rrf`: `R@1=0.9800`, `R@3=1.0000`, `MRR=0.9900` (`25.1 ms`)
   - `hybrid_reranked`: `R@1=0.9400`, **`R@3=1.0000`** (`>= 0.90`), **`MRR=0.9700`** (`>= 0.85`, `1,605.7 ms`) — passes `QG-3` and beats both single-mode baselines.

### Milestone 4 — LangGraph `Plan -> Write -> Verify`, Local CPU DeBERTa-v3 NLI & Persistence (Complete & Verified)

**Delivered & Verified:**
1. **Default `hybrid_rrf` + Selective Cross-Encoder Reranking (`src/medibrief/retrieve/`):** `hybrid_rrf` is the default retrieval path with local CPU `MedCPT-Cross-Encoder` triggered selectively only for ambiguous or low-confidence concepts (recorded transparently via `rerank_triggered` and `rerank_reason`), plus offline-first local HuggingFace loading (`local_files_only=True`) and `chunk_index`-sorted LOINC lookups.
2. **Intent Router, Deterministic Planner, Grounded Writer & Safe Fallback (`src/medibrief/generate/`):** Deterministic `classify_turn_intent()` (`SAFE-01` out-of-scope refusal without LLM calls), deterministic `build_turn_plan()` preserving `ReportIR` clinical-rule precedence and full `[Report p.X]` + `[SRC:chunk_id]` provenance, NVIDIA NIM `GroundedExplanationWriter` (`SYNTHETIC`/`PUBLIC` only), and zero-LLM deterministic `SAFE-08` Safe Fallback (`fallback.py`).
3. **Local 6-Stage Verify-Before-Show Gate (`src/medibrief/verify/`):** `numbers.py` (Unicode normalization + `SAFE-02` range check), `coverage.py` (checklist/critical/OCR/conflict check), `nli.py` (local CPU `cross-encoder/nli-deberta-v3-small`, refusing remote NLI URLs, zero silent rewriting), `certainty.py` (`medspaCy` ConText hedging/negation), `scope.py` (`SAFE-01`), and `readability.py` (`textstat` FKGL/SMOG soft warning).
4. **Persistence, LangGraph & Service (`src/medibrief/storage/`, `pipeline.py`, `service.py`):** SQLAlchemy 2.0 ORM (`conversations`, `documents`, `report_ir_records`, `messages`, `verification_audit` with monotonic `DataClass` taint escalation and cascade hard-delete), compiled `langgraph` `StateGraph` with bounded verification retries (max 2) -> Safe Fallback, and `MedibriefService` reusing persisted `ReportIR` across follow-ups with zero repeat OCR.
5. **Measured Benchmarks (`eval/m4_pipeline_bench.py`, preserved at `eval/results/m4_pipeline_benchmark.json`):**
   - **Local CPU `DeBERTa-v3` 16-Case NLI Benchmark:** `1.00` contradiction recall (`5/5`), `1.00` contradiction precision (`0` FP), `1.00` supported entailment rate (`6/6`), `1.00` unsupported flag rate (`3/3`), `1.00` uncertain non-contradiction rate (`2/2`), `~54 ms/pair` on CPU.
   - **Live Synthetic Multi-Concept NIM + RAG + DeBERTa-v3 Pipeline (5 turns):** `0` delivered numeric errors, `0` delivered scope violations, `0` delivered coverage omissions, `89.8%` mean claim grounding rate, `135–620 ms` `hybrid_rrf` retrieval latency on clear turns (`3` total selective reranks across all 5 turns), `2,897.8 ms` mean CPU NLI latency, `2/5` turns passing all 6 stages via NIM + `3/5` safely routed to `SAFE-08` deterministic fallback on strict NLI rejections, and `0` outbound network calls verified on `PRIVATE_REAL`/`CREDENTIALED` (`tests/test_zero_egress.py`).

**Known Milestone 4 Limitations (Explicitly Tracked — Not Silently Treated as Resolved):**
1. **NLI Fallback (`3/5` benchmark turns):** Three of five live synthetic benchmark turns (`us_pdf_full_explanation`, `indian_pdf_full_explanation`, `indian_followup_sgpt`) routed to deterministic `SAFE-08` fallback after strict `cross-encoder/nli-deberta-v3-small` rejection of terse verb-less bullets, pronoun-only sentences, and Hemoglobin vs. HbA1c premise collisions.
2. **Mean FKGL (`8.98` vs. target `<= 8.0`):** Single-concept follow-ups achieved `7.19` and `7.39`, while dense multi-panel reports with multi-syllable clinical terminology raised overall mean FKGL to `8.98`.
3. **Mean Pipeline Latency (`44.3 s` / `44,290.4 ms`):** Driven by multi-attempt remote NVIDIA NIM reasoning-model calls plus local CPU selective reranking and NLI verification (`23.9 s` on Turn 2 follow-up).
4. **Live PostgreSQL 16 Container Smoke Test Not Yet Performed:** SQLAlchemy 2.0 ORM (`src/medibrief/storage/`) and `docker-compose.yml` target PostgreSQL 16 and were verified end-to-end via the SQLite adapter (`tests/test_storage.py`, `eval/m4_pipeline_bench.py`), but a live Docker PostgreSQL 16 container smoke test has not yet been executed.

### Milestones 5–6 (Post-M4 Incremental Delivery)
- **M5:** Minimal ChatGPT-style Streamlit UI, `B1`–`S4` ablation evaluation, `hf_demo` upload lockout.
- **M6:** Public/synthetic multi-report expansion (radiology, pathology, discharge, clinical notes), Hindi post-verification translation, blinded clinician PEMAT study.

---

## 4. Risk Register & Contingencies

| Risk | Severity | Contingency |
|---|---|---|
| **NVIDIA NIM model ID rotated or deprecated** | Medium | Never hardcode unverified model IDs; discover live models via `GET /v1/models` (`medibrief.llm.discovery`) and optionally enable `NVIDIA_VERIFY_MODEL_BEFORE_GENERATE=true`. |
| **NVIDIA NIM HTTP 429 rate-limit / trial credit exhaustion** | Medium | Respect NVIDIA API Trial Terms (~40 RPM dynamic throttling, no free-tier limit increases), honor short `Retry-After <= 5s`, cap `NVIDIA_MAX_RETRIES=2`, fail fast on long cooldowns (`ProviderRateLimitError`), and cache repeated `SYNTHETIC`/`PUBLIC` evaluation prompts via `PromptCache`. |
| **Reasoning models exhaust `max_tokens` inside `reasoning_content`** | Medium | Enforce `max_tokens >= 4096` for reasoning models (`nvidia/nemotron-3-ultra-550b-a55b`) on multi-row extraction/planning, use non-thinking `poolside/laguna-xs-2.1` for fast structured lab extraction, and fail explicitly with `StructuredOutputError` if `finish_reason == "length"` yields empty `content`. |
| **Specific NIM model lacks strict `json_schema` support** | Medium | Verify live with `--probe-structured <model-id>` before assigning to `NVIDIA_EXTRACTION_MODEL`; switch to a live-verified JSON-schema-capable NIM model or configure `NVIDIA_STRUCTURED_OUTPUT_MODE=json_object` with Pydantic validation. |
| **Accidental cloud transmission of private or credentialed data** | Critical | Double-gate fail-closed checks (`LLMRouter` + `NvidiaNimProvider`), strict taint propagation, `PRIVATE_REAL` default, non-private-only cache, and automated zero-network-call tests. |
| **Local laptop RAM pressure from non-LLM OCR/RAG/NLI** | Low | Lazy-load Docling OCR, keep `MedCPT` & `DeBERTa-v3` on CPU, and cap local PostgreSQL `shared_buffers=256MB` (zero GPU VRAM consumed by LLMs). |
