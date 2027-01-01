# Medibrief AI — Decision Log & Open Questions

**Version:** 2.2 · **Status:** Active Log (NVIDIA NIM Only — Revised Model Strategy Finalized)

**Foundation References:** [research_report.md](research_report.md) · [zero_cost_build_plan.md](zero_cost_build_plan.md)

---

## 1. Purpose & Status Definitions

This log records confirmed product and architectural decisions (`DEC-xxx`), superseded historical decisions, explicit assumptions (`ASM-xxx`), rejected alternatives, and remaining open questions (`OQ-xxx`).

- **Confirmed:** Active and enforced across Medibrief AI code, tests, and specifications.
- **Superseded:** Replaced by a newer explicit architectural decision (retained for audit traceability).
- **Assumed:** Working default; verify empirically at the relevant milestone.

---

## 2. Major Architectural Decision — `DEC-020` (NVIDIA NIM Only)

| Field | Details |
|---|---|
| **ID** | **`DEC-020`** |
| **Status** | **Confirmed (Officially Approved — Supersedes `DEC-004`, `DEC-005`, `DEC-019`)** |
| **Decision** | **NVIDIA NIM (`https://integrate.api.nvidia.com/v1`) is the ONLY LLM provider for Medibrief AI.** All local LLM inference, local LLM model management, GPU LLM loading/unloading, and dual-provider routing/fallback are permanently removed. |
| **Scope Retained Locally** | Non-LLM supporting infrastructure continues running locally on the Windows laptop: Streamlit UI, PDF/OCR (`pypdfium2`, `Docling`, `PaddleOCR`), Presidio PII scrubbing, deterministic clinical rules (`pint`, printed ranges, `critical_values.yaml`), LOINC/`rapidfuzz`/`medspaCy`, concept-anchored RAG (`Qdrant Local`, `bm25s`, `MedCPT` embeddings & cross-encoder), LangGraph orchestration, local 6-stage verification (`DeBERTa-v3` MNLI + deterministic rules + `textstat`), and local PostgreSQL 16. |
| **LLM Tasks on NVIDIA NIM** | Document classification, structured medical information extraction, reasoning & planning, patient-friendly explanation generation, and optional synthetic evaluation judging — all with configurable role model IDs verified dynamically via `GET /v1/models`. |
| **Non-Negotiable Privacy Rule** | Dropping local LLMs does **not** permit sending private or credentialed medical data to cloud endpoints. `SYNTHETIC` and `PUBLIC` datasets are permitted on NVIDIA NIM; `CREDENTIALED` and `PRIVATE_REAL` datasets (including private `ReportIR`, patient identifiers, and private conversation context) are **unconditionally rejected** at both router (`Gate 1`) and provider (`Gate 2`) boundaries with **0 network calls**, no automatic fallback, no silent privacy downgrade, and no cache/log/trace bypass. |
| **Consequences** | Simplifies laptop execution (0 GB local LLM VRAM needed), eliminates dual-provider maintenance complexity, unlocks stronger live-verified NVIDIA NIM models for synthetic/public development and research benchmarks, and hard-enforces that private/credentialed reports cannot be processed by remote LLMs. |

---

## 2.1 Finalized Model & Deployment Strategy — `DEC-021` (Portfolio + Academic Research + Demonstration)

| Field | Details |
|---|---|
| **ID** | **`DEC-021`** |
| **Status** | **Confirmed (Officially Approved & Empirically Verified on Live NVIDIA NIM)** |
| **Project Type & Positioning** | **Portfolio + Academic Research + Demonstration.** Build a high-quality, cloud-powered medical report explanation research prototype that anyone can run and demonstrate without downloading or hosting an LLM locally. **No paid API dependencies and no paid production deployment claims.** |
| **Cloud Provider & Terms** | **NVIDIA NIM free developer access (`https://integrate.api.nvidia.com/v1`)** governed by the **NVIDIA API Trial Terms of Service**: permitted for individual developer exploration, prototyping, testing, academic research, and demonstrations; **commercial and production deployment serving real end-users is explicitly prohibited on the free tier.** |
| **Verified Privacy & Training Terms** | Hosted free-tier endpoints carry **no HIPAA BAA, Cloud DPA, or Zero Data Retention (ZDR)**, and default NVIDIA API Trial Terms permit NVIDIA to collect and use submitted inputs and outputs to improve products and train models. This independently reinforces our permanent hard technical block prohibiting `PRIVATE_REAL` and `CREDENTIALED` data from NVIDIA endpoints. |
| **Verified Usage Limits & Licensing** | Dynamic per-account/per-model throttling (typically ~40 RPM on hosted models, lower under load; no free-tier limit increases; `429` cooldown lockouts on aggressive retries) plus initial trial credit allotments (check live balance in `build.nvidia.com`). Open weights for `NVIDIA-Nemotron-3-Ultra-550B-A55B` carry **OpenMDW License Agreement v1.1** (applicable to self-hosted weights), while calls to `integrate.api.nvidia.com/v1` remain governed by **NVIDIA API Trial Terms**. |
| **Configurability Rule** | Model IDs are **never hardcoded as active defaults** in `src/medibrief/config.py`; all role assignments are configured via `NVIDIA_*_MODEL` environment variables and verifiable live via `medibrief.llm.discovery`. |
| **Strict Model-Family Exclusion** | **Do not use Qwen anywhere in Medibrief AI.** Qwen-family models are excluded from all recommendations, role assignments, evaluation judging, fallbacks, active configurations, source code, and dependencies (enforced by `tests/test_architecture_invariants.py`). |

### Live NVIDIA NIM Account Accessibility Audit (33 Catalog Models in `GET /v1/models`)

Live probing confirmed that **listing in `GET /v1/models` does NOT guarantee inference access** on a free developer account:

- **Eligible Non-Qwen Models Returning HTTP `200` Live Inference (7 models):**
  - **Benchmarked end-to-end (4 eligible models):** `nvidia/nemotron-3-ultra-550b-a55b` (`865 ms` OK probe), `poolside/laguna-xs-2.1` (`411 ms`, non-thinking), `nvidia/nemotron-3.5-super-vl-120b-a12b` (`704 ms`), `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` (`2,300 ms`).
  - **Disqualified after structured probe (1 model):** `nvidia/nemotron-3.5-lightning-30b-a3b` (`2,481 ms` OK probe, `187` reasoning tokens for `"OK"`; exhausted `1,024` reasoning tokens with `content=None` on a 1-row JSON probe).
  - **HTTP `200` liveness only — future non-Qwen evaluation judge candidates, not yet 4-task benchmarked (2 models):** `thinkingmachines/inkling-2-small` (`1,661 ms`), `thinkingmachines/inkling-2-mini` (`649 ms`).
- **Inaccessible / Unusable on This Account (12 models probed):**
  - **HTTP `404` Account Access Restriction (`Not found for account` / `404 page not found`):** `google/gemma-3-12b-it`, `google/gemma-3-4b-it`, `nvidia/cosmos-reason2-8b`, `nvidia/llama-3.1-nemoguard-8b-topic-control`, `nvidia/llama-3.1-nemotron-safety-guard-8b-v3`, `nvidia/nemotron-3.5-decision-8b`.
  - **HTTP `400` Degraded Function:** `nvidia/ising-calibration-1.5-31b` (`DEGRADED function cannot be invoked`).
  - **Client `ReadTimeout` (`20–30 s`):** `moonshotai/kimi-k3.1-pro`, `stepfun-ai/step-5-preview`, `nvidia/nemotron-3.5-bolt-e4b`, `z-ai/glm-5.3-flash`, `minimaxai/minimax-m3.1-flash`.

### Measured Synthetic Medical Benchmark (`eval/model_strategy_bench.py`, `DataClass.SYNTHETIC`)

Tested on a strictly synthetic 7-row US/Indian biochemistry & hematology report (`SGPT/ALT 84 H`, `Potassium 6.4 HH CRITICAL`, `Hemoglobin 11.1 L` sex-stratified, `TSH <0.05 L` comparator, `HbA1c 5.6` normal, `Vitamin B12 310` **missing printed range**, `Sr. Creatinine 0.92` normal) plus a hedged comment (*"cannot exclude early hepatic steatosis"*) and follow-up recommendation:

| Eligible Non-Qwen Model | Classification (`json_schema`, `1024` tok) | Extraction (`json_schema`) | Planning (`json_schema`) | Explanation (`2048` tok, 13 checks) |
|---|---|---|---|---|
| **`nvidia/nemotron-3-ultra-550b-a55b`** *(reasoning)* | **`100.0%`** (`3,234 ms`, `340p/356c = 696` tok, `0` fail) | **`100.0%`** @ `4096` (`12,968 ms`, `382p/1,508c = 1,890` tok, `0` fail) *(truncated JSON at `2048`)* | **`100.0%`** @ `2048` (`6,773 ms`, `1,131p/923c = 2,054` tok, `0` fail) | **`100.0%`** (`9,594 ms`, `1,552p/1,261c = 2,813` tok, `FKGL ~7.97`, `482` words, `0` fail) |
| **`poolside/laguna-xs-2.1`** *(non-thinking)* | `75.0%` (`3,788 ms`, `340p/112c = 452` tok; emitted `discharge_summary`) | **`100.0%`** @ `2048` (`7,913 ms`, `382p/739c = 1,121` tok, `0` fail) | **`100.0%`** @ `2048` (`4,893 ms`, `1,223p/412c = 1,635` tok, `0` fail) | **`100.0%`** (`9,272 ms`, `1,679p/849c = 2,528` tok, `FKGL ~6.50`, `514` words, `0` fail) |
| **`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`** | FAIL (exhausted `1024` reasoning) | FAIL (truncated JSON at `2048`) | `87.5%` (`18,567 ms`, `2,751` tok; missed `critical_alert_true`) | `76.9%` (`17,347 ms`, `3,257` tok, `FKGL ~8.84`; missed B12 missing-range & citations) |
| **`nvidia/nemotron-3.5-super-vl-120b-a12b`** | FAIL (exhausted `1024` reasoning) | FAIL (exhausted `2048` reasoning) | `25.0%` (`12,897 ms`, `3,017` tok; missed 6/8 checks) | FAIL (exhausted `2048` reasoning) |

### Approved Configurable Role Assignments (Based on Measured Quality, Latency & Token Cost)

| Role | Env Variable | Approved Model | Status & Selection Rationale |
|---|---|---|---|
| **Classification** | `NVIDIA_CLASSIFICATION_MODEL` | **`nvidia/nemotron-3-ultra-550b-a55b`** | **Approved.** Only tested model scoring **`100.0%`** (`3.2 s`, `696` tok). `laguna-xs-2.1` misclassified the synthetic lab report as `discharge_summary` (`75.0%`) despite its own rationale calling it a lab report. |
| **Extraction** | `NVIDIA_EXTRACTION_MODEL` | **`poolside/laguna-xs-2.1`** | **Approved.** Achieved **`100.0%`** in `7.9 s` using `1,121` tokens with `0` reasoning-token truncation risk (`39%` faster and `41%` fewer tokens than Nemotron 3 Ultra). *(Optional secondary complex-narrative comparator: `nvidia/nemotron-3-ultra-550b-a55b` with `max_tokens >= 4096`.)* |
| **Planning** | `NVIDIA_PLANNING_MODEL` | **`nvidia/nemotron-3-ultra-550b-a55b`** | **Approved.** **`100.0%`** (`6.8 s`, `2,054` tok) with frontier 550B reasoning depth for critical alerts, missing-range guards, and hedge preservation. |
| **Writer (Explanation)** | `NVIDIA_WRITER_MODEL` | **`nvidia/nemotron-3-ultra-550b-a55b`** | **Approved.** **`100.0%`** across all 13 medical safety, citation, no-range-invention, and hedge checks (`9.6 s`, `2,813` tok, `482` concise words, `FKGL ~7.97`). |
| **Judge (Synthetic Eval)** | `NVIDIA_JUDGE_MODEL` | **Unassigned (`None`)** | **Pending Benchmark (`OQ-004`).** Intentionally left unassigned without falling back to `NVIDIA_WRITER_MODEL` (enforced in `src/medibrief/config.py`) until a suitable non-Qwen evaluation judge (e.g., `thinkingmachines/inkling-2-small` or another newly verified catalog model) is benchmarked. Primary verification remains local deterministic rules + `DeBERTa-v3` MNLI. |

### Engineering Policies Uncovered During Live Model Verification
1. **Reasoning Token Headroom (`max_tokens >= 4096`):** Multi-row structured JSON extraction and complex planning calls to reasoning models (such as `nvidia/nemotron-3-ultra-550b-a55b`) MUST allocate `max_tokens >= 4096` so `reasoning_content` never truncates the final JSON output.
2. **Unicode Typography Normalization (M4 `numbers.py`):** `nvidia/nemotron-3-ultra-550b-a55b` emits typographic narrow no-break spaces (`\u202f`, e.g., `112\u202fmg/dL`) and en-dashes (`\u2013`, e.g., `70–99`). Milestone 4's numeric consistency verifier MUST normalize Unicode spaces and dashes before parsing numbers and units.

---

## 3. Confirmed & Superseded Decisions

| ID | Status | Decision | Rationale / Notes |
|---|---|---|---|
| **DEC-001** | Confirmed | Minimal conversational Streamlit UI (MVP) decoupled via `MedibriefService` | Clean ChatGPT-style UX without dashboard clutter; swappable UI layer. |
| **DEC-002** | Confirmed | Two-Phase LangGraph Orchestration (Ingestion + Multi-Turn Chat) | Eliminates repeat OCR on follow-up turns; explicit `Plan -> Write -> Verify` loop. |
| **DEC-003** | Confirmed | Local PostgreSQL 16 (Docker `127.0.0.1:5432`) for app state; Qdrant Local for KB vectors | Persistent conversation history & sanitized `ReportIR` at `$0` without cloud DB pauses. |
| **DEC-004** | **Superseded by `DEC-020` & `DEC-021`** | ~~Legacy Local 4B Model Pairing (local extraction + MedGemma 4B)~~ | Removed completely (`DEC-020` drops local LLMs; `DEC-021` prohibits Qwen anywhere in the project). |
| **DEC-005** | **Superseded by `DEC-020`** | ~~Sequential Single-Model GPU Loading for Local LLMs~~ | No longer applicable; local LLM inference removed. Laptop runs lightweight CPU non-LLM tools only. |
| **DEC-006** | Confirmed | Python 3.12 pinned via `uv` (`>=3.12,<3.13`) | Avoids ML/NLP wheel failures on host Python 3.14.3. |
| **DEC-007** | Confirmed | Local Two-Tier Permissive Parsing: `pypdfium2` -> `Docling` -> `PaddleOCR` | Zero OCR hallucinations on digital PDFs (`pypdfium2` avoids AGPL `PyMuPDF`), TableFormer grid preservation, bbox provenance. |
| **DEC-008** | Confirmed | Deterministic Local Clinical Rules (`P1`) + Strict Zero Range Fabrication (`SAFE-02`, `SAFE-04`) | Pure Python owns unit conversion, printed reference ranges, critical alerts, and OCR mismatch warnings (`NO_REFERENCE_RANGE`, `STRATIFIED_AMBIGUOUS`). |
| **DEC-009** | Confirmed | Local Concept-Anchored Hybrid RAG (`Exact LOINC` + `bm25s` + `MedCPT` + `RRF` + `MedCPT-Cross-Encoder`) | Prevents naive whole-report retrieval noise (`G2`); caps per-concept context (`300–500` tokens). |
| **DEC-010** | Confirmed | Turn-Aware 6-Stage Local Verify-Before-Show Gate (`<= 2` retries -> Safe Fallback) | Enforces numeric exactness, coverage, local `DeBERTa-v3` NLI faithfulness, certainty, clinical scope, and readability before display. |
| **DEC-011** | Confirmed | Double-Gate Fail-Closed Privacy Guard + Taint Propagation + Medical-Allowlist Presidio + Secret Redaction | Enforced independently at `LLMRouter` and `NvidiaNimProvider`; `PRIVATE_REAL`/`CREDENTIALED` hard-blocked with 0 HTTP requests and zero cache bypass. |
| **DEC-012** | Confirmed | Lab-Report-First Phased Delivery (M0–M5 Labs -> M6 Multi-Report & Hindi) | Validates full vertical slice on structured synthetic ground truth first. |
| **DEC-013** | Confirmed | Public Demo Mode (`MEDIBRIEF_ENV=hf_demo`) Disables Arbitrary File Uploads | Only pre-bundled `SYNTHETIC` reports allowed in public demo mode. |
| **DEC-014** | Confirmed | Store Heavy Local Non-LLM Artifacts & Volumes on `D:` Drive | Preserves `C:` space (`220+ GB` free on `D:`). |
| **DEC-015** | Confirmed | Strict Free / `$0` Discipline & Skip Retired/Paywalled APIs | Uses NVIDIA API developer tier + open-source local supporting tools. |
| **DEC-016** | Confirmed | Single-User Local Mode (No Login Wall; Future-Ready Nullable `user_id`) | Zero onboarding friction locally; schema ready for future multi-user auth. |
| **DEC-017** | Confirmed | Post-Verification Translation Strategy for Hindi (M6D) | Runs all 6 local verification checks before translation. |
| **DEC-018** | Confirmed | Official Project Identity: `Medibrief AI` (`src/medibrief/`, `MEDIBRIEF_*`) | Enforced by automated regression test `tests/test_architecture_invariants.py`. |
| **DEC-019** | **Superseded by `DEC-020`** | ~~Dual-Provider Routing (NVIDIA NIM + Local Fallback)~~ | Simplified to single-provider NVIDIA NIM only (`DEC-020`). |
| **DEC-020** | **Confirmed** | **NVIDIA NIM Only (No Local LLMs, No Dual-Provider Architecture)** | See Section 2 above. Enforced by `tests/test_architecture_invariants.py`. |
| **DEC-021** | **Confirmed** | **Model & Deployment Strategy (Portfolio + Academic Research + Demo; Nemotron 3 Ultra + Laguna-XS 2.1; Strict No-Qwen Policy; Judge Unassigned)** | See Section 2.1 above. Empirically selected via `eval/model_strategy_bench.py`; configurable via `.env`; free NVIDIA API Trial Terms verified (no paid APIs, no paid production claims, zero Qwen usage). |

---

## 4. Explicit Assumptions & Items Requiring Live Verification

| ID | Assumption / Unverified Item | Verification Plan |
|---|---|---|
| **ASM-001** | **Live NVIDIA NIM model catalog & structured-output compatibility:** Exact active model IDs and account-level access on `integrate.api.nvidia.com/v1` can rotate over time (verified live: 8/20 probed catalog models accessible, 6 returned HTTP 404 for account). | Re-verify live via `uv run python -m medibrief.llm.discovery` and `--probe-structured <model-id>` whenever rotating role models in `.env` or enabling `NVIDIA_VERIFY_MODEL_BEFORE_GENERATE=true`. |
| **ASM-002** | **NVIDIA NIM free developer tier rate limits & trial credits:** Dynamic per-model throttling (typically ~40 RPM, lower under load, no free-tier increases) and initial trial credit pools apply under NVIDIA API Trial Terms. | Conserve credits via non-private `PromptCache` (`SYNTHETIC`/`PUBLIC` only), `NVIDIA_MAX_RETRIES=2`, short `Retry-After <= 5s` pacing, and fast-fail `ProviderRateLimitError` on cooldowns. |
| **ASM-003** | **Unverified literature citations (`[Existing, to verify]`):** Secondary claims in `research_report.md` must be verified against primary papers prior to academic submission. | Verify before Milestone 6F manuscript submission. |
| **ASM-004** | **Knowledge-base redistribution terms:** MedlinePlus embedded third-party content and LOINC/UMLS/CHV restrict raw redistribution. | Ship reproducible build scripts (`src/medibrief/kb/`) and maintain `LICENSES.md`. |

---

## 5. Rejected / Deferred Alternatives

- **Local LLM runtimes & dual-provider fallback:** Removed per `DEC-020`.
- **Qwen-family models (any role, judge, or fallback):** Excluded across the entire project per `DEC-021` (enforced by `tests/test_architecture_invariants.py`).
- **Direct Vision-Language Model summarization bypassing OCR/IR/rules:** Rejected — forfeits bbox provenance, printed-range math, and OCR mismatch cross-checking.
- **Deprecated NVIDIA NIM top-level `guided_json`:** Rejected — modern NIM gateways expect standard OpenAI `response_format={"type": "json_schema", ...}`.
- **Cloud vector DBs (Qdrant Cloud, Pinecone, Supabase):** Rejected — local Qdrant on `D:` never auto-pauses or deletes.
- **`PyMuPDF` (AGPL):** Rejected in favor of permissive `pypdfium2` (Apache/BSD).
- **Dashboard / Hospital Portal UI:** Rejected — violates minimal conversational vision.

---

## 6. Remaining Open Questions (Non-Blocking for M0)

| ID | Question | Current Safe Default |
|---|---|---|
| **OQ-001** | **Resolved (`DEC-021`) — Approved NVIDIA NIM pipeline role assignments in `.env`:** Verified via live synthetic benchmark (`eval/model_strategy_bench.py`). | Approved profile: `CLASSIFICATION`/`PLANNING`/`WRITER` -> `nvidia/nemotron-3-ultra-550b-a55b`, `EXTRACTION` -> `poolside/laguna-xs-2.1`. Configurable via `.env`. |
| **OQ-004** | **Non-Qwen Evaluation Judge (`NVIDIA_JUDGE_MODEL`, M5/M6):** Which non-Qwen NVIDIA NIM model (e.g., `thinkingmachines/inkling-2-small`, `inkling-2-mini`, or newly accessible catalog models) should serve as the optional LLM evaluation judge? | **Left unassigned (`None`)** until benchmarked and verified; primary verification relies on local deterministic rules + `DeBERTa-v3` MNLI. |
| **OQ-002** | **Raw uploaded file retention (M1/M4):** Immediate ephemeral purge after local Presidio scrubbing, or opt-in encrypted local archive for cross-session page preview? | **Immediate ephemeral deletion** (maximum privacy). |
| **OQ-003** | **Public HF Spaces synthetic demo (M5):** Deploy a locked synthetic-only HF Spaces demo at M5, or keep Release 1 strictly local-run? | Local-first; `MEDIBRIEF_ENV=hf_demo` upload lockout built in regardless. |
