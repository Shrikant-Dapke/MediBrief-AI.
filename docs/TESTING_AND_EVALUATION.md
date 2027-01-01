# Medibrief AI — Testing & Evaluation Strategy

**Version:** 2.2 · **Status:** Active Specification (NVIDIA NIM Only — Revised Model Strategy Finalized)

**Foundation References:** [research_report.md](research_report.md) · [zero_cost_build_plan.md](zero_cost_build_plan.md) · [PRD.md](PRD.md) · [SECURITY_AND_PRIVACY.md](SECURITY_AND_PRIVACY.md) · [DECISION_LOG.md](DECISION_LOG.md)

---

## 1. Testing & Evaluation Philosophy

**Medibrief AI** treats correctness, NVIDIA NIM API compatibility, privacy blocking, source traceability, and clinical safety as **measured, verified engineering properties**. Never claim live model compatibility or passing results without actually running the test.

```mermaid
flowchart LR
    L1["Level 1: Unit, NVIDIA NIM, Privacy & Invariant Tests (pytest)"] --> L2["Level 2: Live NIM Verification, End-to-End & Ablation Benchmarks"]
    L2 --> L3["Level 3: Blinded Clinician Review (PEMAT + Safety)"]
    L3 --> L4["Level 4: Patient Comprehension Pilot (Ethics-Approved)"]
```

---

## 2. Milestone 0 Verification Requirements (NVIDIA NIM Only)

Every one of these ten verification areas is enforced by automated tests (`pytest`) and/or live NVIDIA NIM probing (`medibrief.llm.discovery`):

| # | Verification Requirement | Automated Test Suite | Live Verification |
|---|---|---|---|
| **1** | **NVIDIA Authentication** | `tests/test_nvidia_nim_provider.py` (`Bearer` header, `401`/`403` -> `ProviderAuthError`, zero retries) | `uv run python -m medibrief.llm.discovery` against live `GET /v1/models` |
| **2** | **Live Model Discovery** | `tests/test_discovery.py` + `tests/test_nvidia_nim_provider.py` (`/v1/models` parsing, filtering, caching) | Live `GET /v1/models` catalog count & listing |
| **3** | **Model Availability Verification** | `tests/test_nvidia_nim_provider.py` (`verify_model()`, `verify_model_before_generate=True` -> `ProviderModelNotFoundError` before `/chat/completions`) | Live role verification against active catalog |
| **4** | **Structured-Output Compatibility** | `tests/test_nvidia_nim_provider.py` + `tests/test_discovery.py` (OpenAI `response_format: json_schema`, zero deprecated `guided_json`, Pydantic validation, `StructuredOutputError`) | Live `--probe-structured <verified-model-id>` with strictly `SYNTHETIC` toy input |
| **5** | **Provider Failure Handling** | `tests/test_nvidia_nim_provider.py` + `tests/test_llm_router.py` (`404`, `500`/`503`, timeouts, malformed JSON, no silent fallback) | Verified via typed exceptions |
| **6** | **Rate-Limit Handling** | `tests/test_nvidia_nim_provider.py` (`429` short `Retry-After` polite retry vs. long cooldown fast-fail `ProviderRateLimitError`) | Polite `nvidia_max_retries=2` cap |
| **7** | **Privacy Enforcement** | `tests/test_privacy_policy.py` + `tests/test_llm_router.py` + `tests/test_nvidia_nim_provider.py` (`SYNTHETIC`/`PUBLIC` allowed; `PRIVATE_REAL`/`CREDENTIALED`/unknown/tainted/`contains_private_context=True` rejected at **both** router & provider boundaries) | Enforced unconditionally in code |
| **8** | **Zero Network Requests for Prohibited Data** | `tests/test_nvidia_nim_provider.py` + `tests/test_llm_router.py` (`MockTransport` call counter asserts `== 0` for all prohibited data classes & tainted contexts; cache bypassed) | `tests/test_zero_egress.py` in M4 |
| **9** | **Secret Redaction** | `tests/test_secret_redaction.py` + `tests/test_nvidia_nim_provider.py` + `tests/test_discovery.py` (`SecretStr`, `SecretRedactingFilter`, `redact_secrets()`, safe `repr()`) | Verified across all CLI & error paths |
| **10** | **Architecture & Policy Invariants** | `tests/test_architecture_invariants.py` (asserts `ProviderName` == `["nvidia_nim"]`, scans active source, tests, eval, config, and README for zero Ollama, zero legacy branding, and zero prohibited model references) | Verified on every `pytest` run |

### 2.1 Live Multi-Model Synthetic Strategy Benchmark (`eval/model_strategy_bench.py`)

Before finalizing approved role assignments (`DEC-021`), we ran a controlled 4-task synthetic medical benchmark (`DataClass.SYNTHETIC`, 7-row US/Indian lab fixture including critical Potassium `6.4 HH`, sex-stratified Hemoglobin `11.1 L`, comparator TSH `<0.05 L`, Vitamin B12 `310` with missing printed range, and hedged *"cannot exclude early hepatic steatosis"*) across eligible live-accessible NVIDIA NIM models (`GET /v1/models` had 33 models; 6 probed models returned HTTP `404` for account; 1 returned HTTP `400` degraded; 5 hit `ReadTimeout`):

| Eligible Model | Classification (`json_schema`) | Extraction (`json_schema`) | Planning (`json_schema`) | Explanation (`13` checks) | Decision |
|---|---|---|---|---|---|
| **`nvidia/nemotron-3-ultra-550b-a55b`** | **`100.0%`** (`3.2 s`, `696` tok) | **`100.0%`** @ `4096` (`13.0 s`, `1,890` tok) | **`100.0%`** (`6.8 s`, `2,054` tok) | **`100.0%`** (`9.6 s`, `2,813` tok, `FKGL ~7.97`, `482` w) | **Approved:** Classification, Planning, Writer |
| **`poolside/laguna-xs-2.1`** *(non-thinking)* | `75.0%` (`3.8 s`, `452` tok; wrong type) | **`100.0%`** (`7.9 s`, `1,121` tok) | **`100.0%`** (`4.9 s`, `1,635` tok) | **`100.0%`** (`9.3 s`, `2,528` tok, `FKGL ~6.50`, `514` w) | **Approved:** Extraction |
| **`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`** | FAIL (`1024` reasoning exhaustion) | FAIL (truncated JSON) | `87.5%` (missed critical alert) | `76.9%` (`FKGL ~8.84`; missed B12/citations) | Disqualified |
| **`nvidia/nemotron-3.5-super-vl-120b-a12b`** | FAIL (`1024` reasoning exhaustion) | FAIL (`2048` reasoning exhaustion) | `25.0%` (missed 6/8 checks) | FAIL (`2048` reasoning exhaustion) | Disqualified |

*(Note: `thinkingmachines/inkling-2-small` and `thinkingmachines/inkling-2-mini` passed HTTP `200` liveness probes only and remain candidate evaluation-judge models pending benchmarking; `NVIDIA_JUDGE_MODEL` is intentionally left unassigned until verified.)*

---

## 3. Milestones 1–5 Component & Integration Test Suites

- **`tests/test_ingest.py` (M1):** MIME/size/page validation, `pypdfium2` fast-path vs. Docling/PaddleOCR escalation, normalized bboxes, unreadable image rejection.
- **`tests/test_presidio.py` (M1):** Indian/US PII redaction + `0` false redactions across 50-term medical eponym/LOINC allowlist + safe `age_years`/`patient_sex` retention.
- **`tests/test_rules.py` (M2):** `pint` conversions, interval/one-sided/qualitative/comparator ranges, `NO_REFERENCE_RANGE`, `STRATIFIED_AMBIGUOUS`, critical values, OCR mismatch warnings.
- **`tests/test_loinc.py` (M2):** LOINC lookup, Indian lab aliases (`SGPT`->`1742-6`, etc.), `rapidfuzz`, `medspaCy` ConText hedging/negation.
- **`eval/retrieval_bench.py` (M3):** 100-query concept benchmark across `bm25s`, `MedCPT`, Hybrid RRF, and Hybrid + `MedCPT-Cross-Encoder` (`Recall@3 >= 0.90`, `MRR >= 0.85`).
- **`tests/test_verifier.py` & `tests/test_multiturn.py` & `tests/test_storage.py` (M4):** 6-stage local verifier (`numbers`, `coverage`, `DeBERTa-v3` NLI, `certainty`, `scope`, `readability`), Safe Fallback after 2x failure, PostgreSQL persistence, zero repeat OCR across follow-ups, and zero outbound requests for `PRIVATE_REAL`.

---

## 4. Clinical Safety Metrics & Ablation Protocol

### Severity-Weighted Omission Rate (`SWOR`)
From [research_report.md §11.1](research_report.md), key facts carry severity weights (`critical = 5`, `important/abnormal = 3`, `minor = 1`):

$$\text{SWOR} = \frac{\sum_i w_i \cdot \text{omitted}_i}{\sum_i w_i}$$

- **Critical-Omission Rate Target:** `0.0%` on the synthetic lab gold set.
- **Numeric Error Rate Target:** `0.0%` against `ReportIR`.
- **Certainty-Preservation Accuracy Target (M6):** `>= 95%` on hedged findings.
- **Ablation Variants (`eval/run_eval.py`, `SYNTHETIC`/`PUBLIC` datasets on live-verified NVIDIA NIM models):**
  - `B0`: Original report (reference)
  - `B1`: Plain NVIDIA NIM prompting
  - `B2`: `B1` + naive whole-report RAG
  - `S1`: Structured `ReportIR` + local deterministic rules
  - `S2`: `S1` + local concept-anchored hybrid RAG + reranker
  - `S3`: `S2` + deterministic plan-then-write checklist
  - `S4`: `S3` + 6-stage local Verify-Before-Show gate (**Full Medibrief AI**)

---

## 5. Release Quality Gates

| Gate | Milestone | Mandatory Checks | Hard Pass Threshold |
|---|---|---|---|
| **QG-0** | M0 (NVIDIA NIM Core & Model Strategy) | All 10 verification requirements above (`pytest`, `ruff`, `mypy`, zero Ollama/prohibited-model invariants, live NIM `/v1/models` & synthetic structured-output probe) + synthetic strategy benchmark (`eval/model_strategy_bench.py`) & `DEC-021` verified | `100%` pass |
| **QG-1** | M1 (Local Ingest & PII) | Native PDF exact match / Degraded scan exact match / Synthetic PII recall / Medical allowlist false redactions | `>= 95%` / `>= 90%` / `100%` / `0` |
| **QG-2** | M2 (Extract & Rules) | Extraction F1 / Deterministic lab-flag accuracy / OCR mismatch detection / Critical value detection | `>= 0.95` / `100%` / `100%` / `100%` |
| **QG-3** | M3 (Local Hybrid RAG) | 100-query benchmark `Recall@3` & `MRR` + beats single-mode baselines | `Recall@3 >= 0.90`, `MRR >= 0.85` |
| **QG-4** | M4 (Verified Engine) | Numeric errors / Missed abnormal or critical items / Scope violations / Mean FKGL / Zero-network-call private test | `0` / `0` / `0` / `<= 8.0` / `100%` pass |
| **QG-5** | M5 (MVP Release) | All 7 PRD journeys passing + `S4` beats `B1` & `B2` on safety & omissions + `hf_demo` upload lockout | `100%` pass |
| **QG-6** | M6 (Multi-Report) | Certainty-preservation accuracy on public/synthetic hedged reports / Zero malignancy scope violations | `>= 95%` / `0` |
