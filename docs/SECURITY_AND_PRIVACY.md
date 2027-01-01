# Medibrief AI — Security, Privacy & Medical Safety Specification

**Version:** 2.2 · **Status:** Active Specification (NVIDIA NIM Only — Revised Model Strategy Finalized)

**Foundation References:** [research_report.md](research_report.md) · [zero_cost_build_plan.md](zero_cost_build_plan.md) · [PRD.md](PRD.md) · [TRD.md](TRD.md) · [DECISION_LOG.md](DECISION_LOG.md)

---

## 1. Security & Privacy Threat Model

With **NVIDIA NIM** as the sole LLM provider (`DEC-020`), privacy enforcement at the remote API boundary is **strictly non-negotiable**. Dropping local LLM inference does **not** authorize transmitting private or credentialed medical data to NVIDIA cloud endpoints.

| Threat ID | Threat Scenario | Potential Impact | Primary Defense |
|---|---|---|---|
| **T1** | Transmission of `PRIVATE_REAL` reports, `CREDENTIALED` datasets (e.g., MIMIC), extracted private `ReportIR`, patient identifiers, or private conversation context to NVIDIA NIM | Severe privacy / HIPAA / DPDP / DUA breach | Double-gate fail-closed `DataClass` enforcement at **both** `LLMRouter` (Gate 1) and `NvidiaNimProvider` (Gate 2), taint propagation across all context inputs, `PRIVATE_REAL` default, and automated zero-network-call tests. |
| **T2** | Bypassing privacy restrictions through automatic fallback, silent privacy downgrade, prompt caching, logging, tracing, or background jobs | Covert PHI leakage or reuse | No fallback LLM provider exists; `PromptCache` unconditionally rejects `PRIVATE_REAL` and `CREDENTIALED` (no override flag); logs and traces scrub PII and credentials; background/async tasks inherit strict taint propagation. |
| **T3** | `NVIDIA_API_KEY` or other credentials leaked in source code, logs, stack traces, discovery reports, or traces | Credential compromise | Pydantic `SecretStr` (`repr=False`), `.env` `.gitignored`, mandatory `SecretRedactingFilter` & `redact_secrets()` stripping `nvapi-*` and Bearer tokens from all logs and exceptions. |
| **T4** | Unredacted PII persisted in local PostgreSQL or trace logs | Unnecessary local disk exposure | Local Microsoft Presidio PII scrubbing before persistence (with Medical Allowlist protecting clinical eponyms and LOINC terms) and immediate ephemeral raw-upload purging. |
| **T5** | Prompt injection in uploaded synthetic/public PDFs or LLM hallucination / unsafe medical advice | Unsafe clinical output | Schema-constrained extraction boundary, deterministic local rules (`P1`), 6-stage local Verify-Before-Show gate (`P5`), Safety Router, and deterministic Safe Fallback. |
| **T6** | Public demo user uploads personal medical file to an NVIDIA-NIM-backed web demo | Unintended PHI exposure | Public demo mode (`MEDIBRIEF_ENV=hf_demo`) **disables arbitrary file uploads** and permits only bundled `SYNTHETIC` sample fixtures. |
| **T7** | Local supporting services (PostgreSQL, Streamlit, Phoenix) exposed over LAN/Wi-Fi | Unauthorized local network access | Bind all local services strictly to loopback (`127.0.0.1`). |

---

## 2. Data Classification, Taint Propagation & Double-Gate Enforcement

Every document, `ReportIR`, conversation, and `LLMRequest` entering Medibrief AI MUST carry an explicit `DataClass` (`src/medibrief/privacy/data_class.py`).

### 2.1 Classification Policy Matrix

| `DataClass` | Examples | NVIDIA NIM (`integrate.api.nvidia.com/v1`) | Non-Private PromptCache | Public Demo (`hf_demo`) |
|---|---|---|---|---|
| **`SYNTHETIC`** | Programmatically generated lab/clinical reports with zero real-person data | **Permitted** | Permitted | Permitted |
| **`PUBLIC`** | Openly licensed datasets (`Open-i`, `BioLaySumm` open track, `PLABA`) | **Permitted** *(verify dataset licence)* | Permitted | Permitted *(verify licence)* |
| **`CREDENTIALED`** | Restricted datasets (`MIMIC-IV-Note`, `MIMIC-CXR`) | **PROHIBITED (HARD BLOCKED)** | **PROHIBITED** | **HARD BLOCKED** |
| **`PRIVATE_REAL`** | Any real patient, family, or clinical report — **even after Presidio PII scrubbing** | **PROHIBITED (HARD BLOCKED)** | **PROHIBITED** | **HARD BLOCKED** |

### 2.2 Non-Negotiable Fail-Closed Invariants
1. **Fail-Closed Default:** `LLMRequest.data_class` and arbitrary uploads default unconditionally to `DataClass.PRIVATE_REAL`. Any missing, `None`, empty, or unrecognized classification resolves fail-closed to `PRIVATE_REAL` and is rejected.
2. **Strict Taint Propagation:** `resolve_effective_data_class()` selects the strictest class across primary data and every attached context (`context_data_classes`) using `PRIVATE_REAL (3) > CREDENTIALED (2) > PUBLIC (1) > SYNTHETIC (0)`. Setting `contains_private_context=True` unconditionally forces `PRIVATE_REAL`.
3. **Double-Gate Rejection (Router + Provider Boundaries):**
   - **Gate 1 (`LLMRouter.validate_request_privacy()`):** Enforces `assert_provider_allowed(ProviderName.NVIDIA_NIM, ...)` **before** cache lookup, model resolution, or provider dispatch.
   - **Gate 2 (`NvidiaNimProvider.generate()`):** Independently enforces `assert_provider_allowed()` as its very first action **before** accessing `NVIDIA_API_KEY`, constructing payloads, or initiating any HTTP request. Even direct calls bypassing `LLMRouter` execute **zero network requests** on prohibited data.
4. **Zero Fallback, Zero Downgrade, Zero Bypass:**
   - Unapproved provider names are unconditionally rejected (`APPROVED_LLM_PROVIDERS = {"nvidia_nim"}`).
   - No automatic fallback exists when a request is blocked or when NVIDIA NIM returns an error.
   - `PromptCache.is_cacheable()` returns `True` strictly for `SYNTHETIC` and `PUBLIC` — there is no bypass flag to cache `PRIVATE_REAL` or `CREDENTIALED` data.
   - Automated PII scrubbing (Presidio) never downgrades a `PRIVATE_REAL` or `CREDENTIALED` document to `SYNTHETIC` or `PUBLIC`.

---

## 3. Local PII Protection & Credential Hygiene

### 3.1 Local Presidio Pipeline (`src/medibrief/privacy/presidio_filter.py`)
Runs locally on CPU after OCR/text extraction:
- Redacts direct identifiers (names, phones, emails, addresses, DOB, Indian `AADHAAR`/`PAN`/`ABHA`/`+91`, US `SSN`/`MRN`/`UHID`/lab accession IDs).
- Applies a **Medical Allowlist** protecting clinical eponyms (*Hodgkin*, *Hashimoto*, *Graves*, *Crohn*, *Barrett*, *Gilbert*, *Bilirubin*, *Troponin*, *Creatinine*, *HbA1c*, *SGPT*, *SGOT*, *eGFR*) from false `PERSON` redaction.
- Retains only non-identifying `patient_age_years` and `patient_sex` strictly for matching sex/age-stratified printed lab reference ranges.

### 3.2 Credential & API Key Hygiene (`src/medibrief/privacy/redaction.py`)
- `NVIDIA_API_KEY`, `HF_TOKEN`, and `UMLS_API_KEY` live exclusively in `.env` / environment variables (`.env` `.gitignored`) and are wrapped in Pydantic `SecretStr` (`repr=False`).
- `redact_secrets()` and `SecretRedactingFilter` scrub `nvapi-*`, `Bearer <token>`, and all configured secret values from logs, HTTP error messages, and `LLMProviderError` exceptions.
- `NvidiaNimProvider.__repr__()` never exposes raw API keys.

### 3.3 Ephemeral Raw Upload Lifecycle
- Raw uploaded bytes live only in memory/temp buffers during local parsing and Presidio scrubbing and are purged immediately in a `finally` block. Deleting a conversation executes a cascading hard delete across local PostgreSQL 16.

---

## 4. Medical Safety Framework (`SAFE-01` – `SAFE-08`)

All eight clinical safety invariants remain strictly enforced locally across every permitted NVIDIA NIM workflow:

| Safety ID | Invariant | Technical Enforcement |
|---|---|---|
| **SAFE-01** | **No Diagnosis, Prescription, or Treatment Directives** | `intent.py` routes advice/diagnosis requests to an educational boundary + doctor-question helper; local `scope.py` blocks diagnostic/prescriptive claims in every draft. |
| **SAFE-02** | **Zero Fabrication of Values, Ranges, or Findings** | Local `ranges.py` sets `NO_REFERENCE_RANGE` when printed ranges are absent; local `numbers.py` checks every patient-attributed number/unit against `ReportIR`; local `nli.py` rejects unsupported clinical claims. |
| **SAFE-03** | **Strict Certainty & Hedge Preservation** | Local `medspaCy` ConText tags `possible`/`absent`/`conditional` findings and verbatim `hedge_phrase` spans; local `certainty.py` blocks certainty escalation. |
| **SAFE-04** | **Printed Reference Range Fidelity** | Local `ranges.py` evaluates lab values exclusively against the reference range printed on the report (flagging sex/age-stratified ambiguity rather than guessing). |
| **SAFE-05** | **Critical Value & Urgent Finding Escalation** | Local Safety Router triggers on `critical_values.yaml`, urgent follow-up recommendations, suspected malignancy, or pediatric/pregnancy context — prepending calm prompt-review guidance with zero speculation. |
| **SAFE-06** | **Explicit Separation of Report Findings vs. General Education** | Prompt templates and output Markdown separate *"What Your Report Shows"* (`[Report p.X]`) from *"General Medical Context"* (`[MedlinePlus / NCI]`). |
| **SAFE-07** | **OCR Integrity Cross-Check** | Disagreements between printed lab flags (`H`/`L`) and computed flags set `ocr_mismatch_warning=True`, prompting visual verification on the original document. |
| **SAFE-08** | **Deterministic Safe Fallback & Mandatory Disclaimer** | On 2x verifier failure or NVIDIA NIM outage, local `fallback.py` renders a verified `ReportIR` table + verbatim local MedlinePlus glossary + doctor-review prompt. Every session displays an educational disclaimer. |

---

## 5. Regulatory, Compliance & Licensing Posture

> [!NOTE]
> Medibrief AI is a **Portfolio, Academic Research, and Demonstration** prototype — **not** a certified medical device, clinical service, or paid production deployment.

- **Verified NVIDIA API Trial Terms & Privacy Catch (`DEC-021`):** Hosted free developer access on `build.nvidia.com` / `integrate.api.nvidia.com/v1` is governed by the **NVIDIA API Trial Terms of Service**:
  - **Non-Commercial / Non-Production Restriction:** Permitted strictly for individual developer exploration, prototyping, testing, academic research, and evaluation/demonstration. Commercial use and production deployment serving real end-users are prohibited on the free tier.
  - **No HIPAA BAA / Cloud DPA / ZDR + Default Model-Improvement Clause:** Free trial endpoints are not covered by a Cloud DPA, HIPAA BAA, or Zero Data Retention guarantee, and default trial terms permit NVIDIA to collect and use submitted inputs and outputs to improve products and train models. This independently reinforces our permanent hard technical block against transmitting `PRIVATE_REAL` or `CREDENTIALED` medical data to NVIDIA NIM.
  - **Rate Limits & Credits:** Dynamic per-account/per-model throttling (typically ~40 RPM, lower under shared load, no free-tier limit increases) and initial trial credit allotments apply; Medibrief AI paces retries conservatively (`NVIDIA_MAX_RETRIES=2`) and caches repeated non-private prompts locally (`PromptCache`).
- **Private Health Data & DPDP Act / HIPAA Posture:** Because NVIDIA NIM is the sole LLM provider and lacks HIPAA/DPA/ZDR on the free developer tier, `PRIVATE_REAL` and `CREDENTIALED` medical data are unconditionally blocked from cloud LLM inference at both router (`Gate 1`) and provider (`Gate 2`) boundaries with zero outbound HTTP calls.
- **Public Demo Lockout (`MEDIBRIEF_ENV=hf_demo`):** Arbitrary file uploads are code-disabled; only pre-loaded `SYNTHETIC` demonstration reports may be selected.
- **Licences (`LICENSES.md`):** Track attribution and terms for NVIDIA API Trial Terms, Nemotron 3 Ultra (`OpenMDW v1.1` open weights vs. hosted API Trial Terms), `poolside/laguna-xs-2.1`, MedlinePlus, NCI Dictionary, LOINC, UMLS/CHV, MedCPT, DeBERTa-v3, Docling, `pypdfium2`, Presidio, Qdrant, and PostgreSQL.
