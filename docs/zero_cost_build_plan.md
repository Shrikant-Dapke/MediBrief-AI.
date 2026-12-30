# Medical Report Summarization RAG — Zero-Cost (`$0`) Build Plan

**Version 1.0 · 28 Dec 2026**
Companion to [research_report.md](research_report.md), which covers the literature review, research gaps, and academic evaluation design. This document translates that architecture into a **strictly `$0` engineering plan** tailored to your local hardware, free open-source tools, and zero-credit-card APIs.

> [!IMPORTANT]
> **Three Non-Negotiable `$0` & Safety Rules**
> 1. **Never attach a credit card or enable billing** on any cloud account. If a provider requires billing to unlock an API, skip it and use the local alternative below.
> 2. **Local-first by default.** Your laptop runs Ollama, embeddings, hybrid search, Qdrant, OCR, and the UI with zero recurring cost and zero rate limits. Free cloud APIs are optional accelerators, never hard dependencies.
> 3. **Never send real patient reports or MIMIC data to free cloud APIs.** Free tiers (including Google AI Studio / Gemini free tier) allow prompts and outputs to be reviewed and used to improve provider models. Enforce a code-level guard so only `synthetic` or `public` documents can leave your machine.

> [!NOTE]
> Free-tier quotas and supported model lists change frequently. Rate limits below reflect web research conducted on **28 Dec 2026** and are marked *(approx. — verify in provider dashboard)*.

---

## 1. Local Hardware Assessment & `$0` Compute Map

Hardware verified directly on this machine:

| Component | Measured Spec | Practical Implication for This Project |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 3050 Laptop (**6,144 MiB / 6 GB VRAM**) | 4-bit **4B models** (e.g., Qwen3 4B, MedGemma 4B, Gemma 3 4B) run fully on GPU. 4-bit **7B–8B models** run with short context or partial CPU offload. Larger models (27B–32B) and QLoRA fine-tuning belong on Kaggle. |
| **RAM** | **15.7 GB** (~16 GB) | Enough to run Docling/OCR, MedCPT embeddings, embedded Qdrant, and a 4B–8B Ollama model locally (avoid loading everything at full precision simultaneously). |
| **CPU** | 13th Gen Intel Core i5-13450HX | Fast enough for PDF parsing, OCR, BM25, and Presidio PII scrubbing. |
| **Disk** | **220.1 GB free on `D:`** (75.6 GB free on `C:`) | Ample space for quantized GGUF weights (~3–5 GB each), LOINC/MedlinePlus knowledge bases, and Qdrant indexes. Store data/models on `D:`. |
| **Installed** | Ollama `0.40.15` (daemon stopped), Docker `29.10.1`, Python `3.14.3` | Ready for local inference and containers. **Use Python 3.12 for the project venv** (see warning below). |

> [!WARNING]
> Your system Python is **3.14.3**, which is very new; core ML/NLP wheels (`torch`, `spacy`, `scispacy`, `docling`, `paddleocr`) frequently lag behind brand-new Python releases. Create an isolated **Python 3.12** environment using `uv` (free):
> ```powershell
> uv python install 3.12
> uv venv --python 3.12
> ```

### Where Each Workload Runs (`$0` Everywhere)

| Workload | Execution Environment | Cost |
|---|---|---|
| Daily dev, parsing, local RAG, real/private reports | **Your laptop** (Ollama + local Qdrant + local embeddings) | `$0` |
| Fast prototyping & LLM-as-a-Judge on **synthetic/public data only** | Free APIs: **Google AI Studio (Gemini)** & **Groq** | `$0` |
| Large open models (27B–32B), batch eval sweeps, QLoRA fine-tuning | **Kaggle Notebooks** (2× T4 GPUs, ~30 hrs/week free, 12-hr sessions) + Google Colab T4 backup | `$0` |
| Public portfolio / research demo (synthetic reports only) | **Hugging Face Spaces** (CPU Basic: 16 GB RAM, 2 vCPU, auto-wake) | `$0` |

---

## 2. Complete `$0` Tool & Library Stack

Every tool below is open source or has a genuine no-card free tier.

| Layer | `$0` Choice | Why It Fits This Build | Paid Service Replaced |
|---|---|---|---|
| **Env & packaging** | Python 3.12 + **uv** | Fast installs, manages Python 3.12 cleanly alongside 3.14 | — |
| **Native PDF extraction** | **pypdfium2** (Apache/BSD) or **PyMuPDF** (AGPL) | Instant text + bounding boxes for born-digital lab PDFs | Adobe PDF Extract API |
| **Layout, tables & OCR** | **Docling** (MIT) + RapidOCR; **PaddleOCR** fallback for poor/skewed scans | Docling's TableFormer preserves *Test → Value → Unit → Reference Range* alignment and bounding boxes | AWS Textract, Azure Document Intelligence |
| **PII de-identification** | **Microsoft Presidio** (MIT) | Strips patient name, phone, email, IDs locally before downstream steps | Paid PHI/PII redaction APIs |
| **Local LLM server** | **Ollama** (already installed) | Runs GGUF models on your RTX 3050; supports JSON-schema `format` & OpenAI-compatible API | OpenAI / Anthropic APIs |
| **Local models (6 GB VRAM)** | **Qwen3 4B** (extraction/JSON), **MedGemma 4B** (medical explanation), **Qwen3 8B** (tight fit / partial offload) | Strong structured extraction + medically tuned open weights | Frontier paid APIs |
| **Provider abstraction** | **LiteLLM** (MIT) | Single interface across Ollama, Gemini, Groq, and OpenRouter; enables data-class routing guard | — |
| **Schema enforcement** | **Pydantic v2** + Ollama `format` / Gemini `response_schema` (or `instructor`) | Forces valid JSON Report IR even from 4B models | — |
| **Deterministic lab rules** | **pint** (unit conversion) + pure Python + YAML critical-value table | Computes `LOW / NORMAL / HIGH / CRITICAL` deterministically against the report's printed range | — |
| **Medical NLP & linking** | **scispaCy**, **medspaCy** (ConText negation/uncertainty), **rapidfuzz** | Detects medical terms, distinguishes *"no evidence of"* vs. *"possible"*, fuzzy-matches LOINC aliases (e.g., `SGPT` → `ALT`) | Amazon Comprehend Medical |
| **Embeddings (local)** | **MedCPT** (`MedCPT-Query-Encoder` + `MedCPT-Article-Encoder`); **BGE-M3** later for Hindi | MedCPT was the strongest single biomedical retriever in MedRAG; runs locally with zero API limits | OpenAI / Cohere Embeddings |
| **Keyword / hybrid search** | **bm25s** (or Qdrant sparse vectors) + Reciprocal Rank Fusion (RRF) | Captures exact lab abbreviations (`HbA1c`, `eGFR`, `TSH`) that dense embeddings blur | — |
| **Reranker (local)** | **MedCPT Cross-Encoder** (or `BAAI/bge-reranker-v2-m3`) | High-precision reranking of top-15 candidates down to top-3 | Cohere Rerank |
| **Vector database** | **Qdrant Local Mode** (on-disk embedded Python client or local Docker) | Free, unlimited, hybrid search + metadata filtering, never pauses or deletes after inactivity | Pinecone, Qdrant Cloud |
| **Pipeline orchestration** | **LangGraph** (MIT) | Clean state graph for the *plan → write → verify → retry / safe-fallback* loop | — |
| **Fact & safety verification** | Local NLI model (`DeBERTa-v3` MNLI / AlignScore) + Python rule checks + **textstat** | Checks numeric exactness, checklist coverage, entailment, hedge preservation, scope, readability | Paid guardrail APIs |
| **RAG evaluation** | **pytest** + **Ragas** / **DeepEval** (using local or synthetic-only Gemini judge) | Automated regression suite for extraction, retrieval, faithfulness, and omissions | Paid eval platforms |
| **Tracing & observability** | **Arize Phoenix** (open source, local) | Inspect prompts, retrieved chunks, latency, and verifier retries in a local web UI | Paid LangSmith / Helicone |
| **Caching & rate-limit safety** | **diskcache** (or SQLite) + **tenacity** | Caches LLM responses by prompt hash; exponential backoff on HTTP 429 | — |
| **Frontend UI** | **Streamlit** (or **Gradio**) | Side-by-side PDF highlight view + layered patient explanation | Custom paid frontend hosting |
| **Public hosting** | **Hugging Face Spaces** (CPU Basic: 16 GB RAM, 2 vCPU) | Free, sleeps after ~48 h inactivity and auto-wakes on next visit | Paid VPS / Render / Railway |
| **Fine-tuning (optional)** | **Unsloth + QLoRA** on **Kaggle** (2× T4) | Fits 4B–8B fine-tuning inside free T4 VRAM | RunPod / Lambda Labs |

---

## 3. Free API Keys & Accounts to Create

Every account below costs **`$0` and requires no credit card**. **MVP?** indicates whether you need it in Weeks 0–10.

| # | Account / Env Var | What It Powers | Where to Sign Up | MVP? | Limits & Important Caveats *(approx. as of Dec 2026)* |
|---|---|---|---|---|---|
| 1 | **Hugging Face Token** (`HF_TOKEN`) | Downloading weights (MedCPT, BGE-M3, MedGemma) and deploying Spaces | `huggingface.co/settings/tokens` | **Yes** | Use a read-only token for downloads (write token only for Space deploy). **MedGemma is gated**: accept Google's HAI-DEF licence on the model page first. |
| 2 | **Google AI Studio Key** (`GEMINI_API_KEY`) | Fast Flash/Flash-Lite inference, vision OCR benchmarks, LLM judge on **synthetic/public data only** | `aistudio.google.com` | **Recommended** | Free tier has strict RPM/TPM/RPD caps (check live AI Studio dashboard). **Prompts may be used to train Google models.** **Never link a billing account.** |
| 3 | **Groq API Key** (`GROQ_API_KEY`) | Ultra-fast open-model sweeps (`qwen` / `gpt-oss` variants) on **synthetic/public data only** | `console.groq.com` | Optional | Approx. **10 RPM**, **100 RPD/model**, **~8k TPM / 200k TPD** org-wide. Available free models rotate frequently. |
| 4 | **OpenRouter Key** (`OPENROUTER_API_KEY`) | Testing multiple `:free` open models through one endpoint | `openrouter.ai` | Optional | Approx. **20 RPM / 50 RPD** on a `$0` account (failed calls count). **Skip the `$10` credit upgrade** to stay at `$0`. |
| 5 | **UMLS Licence + UTS Key** (`UMLS_API_KEY`) | UMLS, SNOMED CT, RxNorm, Consumer Health Vocabulary (CHV) downloads & terminology API | `uts.nlm.nih.gov` | **Yes** *(apply Day 1)* | Free for research/non-commercial/licensed use, but manual approval can take **several business days**. |
| 6 | **LOINC Account** | Downloading the official LOINC CSV table for lab test standardization | `loinc.org` | **Yes** | Free account; attribution required. |
| 7 | **MedlinePlus (XML + Connect + Search API)** | Authoritative patient-friendly lab test & health-topic explanations | `medlineplus.gov/xml.html` & `connect.medlineplus.gov/service` | **Yes** | **No API key required!** Bulk daily XML dumps for offline KB + keyless LOINC lookup API (`~85 req/min` on search service). Attribution required. |
| 8 | **NCI Dictionary APIs** | Plain-language oncology, genetics, and drug definitions | `webapis.cancer.gov` | Recommended | **No API key required** for public glossary/drug REST endpoints; check terms per dataset. |
| 9 | **NCBI E-utilities Key** (`NCBI_API_KEY`) | Pulling PubMed abstracts if you expand KB with literature | NCBI Account Settings | Optional | Free; raises rate limit from 3 req/s to 10 req/s. |
| 10 | **Kaggle Account** (phone-verified) | Free **2× T4 GPU** notebooks (~30 hrs/week, resets Sat 00:00 UTC) | `kaggle.com` | **Yes** (eval / 27B / QLoRA) | Max 12 hrs/session. |
| 11 | **PhysioNet Credentialing** | MIMIC-IV-Note & MIMIC-CXR real de-identified clinical reports | `physionet.org` (requires free CITI training) | Later phase | **Strict DUA**: do **not** send MIMIC data to third-party/free cloud LLM APIs; run strictly locally. Verify current PhysioNet LLM policy before use. |
| 12 | **GitHub Account** | Source control + free CI (pytest) for public repos | `github.com` | **Yes** | Never commit `.env` or patient files. |

### Services to **SKIP** (Not Free or Retired as of Dec 2026)
- **GitHub Models free API:** Officially **retired** — ignore older tutorials pointing to `models.inference.ai.azure.com`.
- **Hugging Face Inference Providers:** Free accounts receive **`$0` monthly inference credits** (credits require HF PRO at `$9/mo`). Download models locally or run on Kaggle instead.
- **Mistral API (La Plateforme):** Default free accounts frequently hit `HTTP 402` until prepaid credits are added.
- **Managed Cloud Vector DBs (Qdrant Cloud, Supabase pgvector, Pinecone):** Unnecessary at `$0` — free clusters suspend/pause after 1 week of inactivity (and Qdrant Cloud deletes after 4 weeks). Local Qdrant has zero limits and never sleeps.
- **OpenAI, Anthropic, Cohere, Cerebras (post-trial), paid LangSmith, AWS/Azure/GCP billing:** Not needed.

### Starter `.env.example`

```bash
# Required for model downloads & terminology
HF_TOKEN=
UMLS_API_KEY=

# Optional free cloud accelerators (SYNTHETIC / PUBLIC DATA ONLY)
GEMINI_API_KEY=
GROQ_API_KEY=
OPENROUTER_API_KEY=
NCBI_API_KEY=

# Local-first defaults
LLM_PROVIDER=ollama            # ollama | gemini | groq | openrouter
LOCAL_EXTRACTION_MODEL=qwen3:4b
LOCAL_WRITER_MODEL=medgemma:4b
OLLAMA_BASE_URL=http://localhost:11434
QDRANT_PATH=./data/qdrant
ENABLE_CLOUD_FALLBACK=false    # Only set true for synthetic/public batch runs
```

---

## 4. Privacy & Data-Routing Policy (Enforced in Code)

In a `$0` healthcare project, free cloud APIs are a privacy trap unless strictly isolated. Tag every document with an explicit `data_class` enum and enforce it inside `src/medsumm/llm/router.py`:

| `data_class` | Examples | Local Ollama | Kaggle Private Notebook | Free Cloud APIs (Gemini / Groq / OpenRouter) | HF Spaces Public Demo |
|---|---|---|---|---|---|
| `synthetic` | Synthea + custom generated lab PDFs | Allowed | Allowed | Allowed | Allowed |
| `public` | Open-i, BioLaySumm open track, PLABA | Allowed | Allowed | Allowed *(check dataset licence)* | Allowed |
| `credentialed` | MIMIC-IV-Note, MIMIC-CXR | Allowed | Caution *(private only; verify PhysioNet DUA)* | **BLOCKED** | **BLOCKED** |
| `private_real` | Friends/family/clinic reports (even after Presidio) | Allowed *(after Presidio)* | **BLOCKED** | **BLOCKED** | **BLOCKED** |

```python
# Conceptual guard inside src/medsumm/llm/router.py
if provider != "ollama" and doc.data_class not in {"synthetic", "public"}:
    raise PermissionError(f"Blocked sending {doc.data_class} document to cloud provider '{provider}'.")
```

---

## 5. Core Techniques Adapted for `$0` & Small (4B–8B) Models

Building directly on the **verify-before-show** design in [research_report.md](research_report.md) (§5–§6), these engineering choices make small local models match or beat naive large-model prompting on safety:

1. **Two-Tier Fast-Path Document Parsing**
   - Try `pypdfium2` embedded text extraction first (milliseconds, zero OCR hallucination on digital PDFs).
   - Route to **Docling** (with TableFormer + RapidOCR) when pages contain complex grids or low text density (<50 chars/page), and fall back to **PaddleOCR** for skewed phone photos or degraded scans.
   - Always preserve `(page_num, bbox)` coordinates for click-to-highlight source traceability.

2. **Schema-Constrained Extraction into a Report IR**
   - Never ask a 4B model to "summarize this PDF directly." First extract a strict Pydantic **Report Intermediate Representation (IR)** using Ollama's JSON schema `format` parameter.
   - Example fields for labs: `test_name`, `loinc_code`, `raw_value`, `numeric_value`, `comparator` (`<`, `>`, `=`), `unit`, `ref_low`, `ref_high`, `printed_flag`, `computed_flag`, `critical_flag`, `source_page`, `source_bbox`.

3. **Deterministic Rules Own Every Checkable Fact**
   - Normalize units via `pint` (e.g., `mg/dL` vs `mmol/L`).
   - Compare numeric value against the **reference range printed on the patient's own report** (never an LLM's memorized generic range).
   - Check against a curated YAML critical-value table (e.g., severe hyperkalemia, critical hypoglycemia, severe anemia).
   - **OCR Sanity Cross-Check:** If the lab's `printed_flag` (`H`/`L`) disagrees with `computed_flag`, emit an `ocr_mismatch_warning` asking the user to verify that row visually!

4. **Concept-Anchored Hybrid RAG (Not Whole-Report RAG)**
   - Naive whole-report retrieval pulls noisy, irrelevant passages (observed in BioLaySumm 2025). Instead, run one small focused query **per abnormal lab test or extracted clinical concept** (plus direct LOINC lookup into local MedlinePlus records).
   - Combine **BM25** (`bm25s`) + **MedCPT** asymmetric encoders (`Query-Encoder` for concept query, `Article-Encoder` for KB passages), fuse with **Reciprocal Rank Fusion (RRF)**, and rerank the top 15 down to **top 3** with `MedCPT-Cross-Encoder`.
   - Keep retrieved context short (~300–500 tokens per item) — critical for avoiding "lost in the middle" on 4B–8B local models.

5. **Plan-Then-Write Decomposition**
   - Deterministic Python code builds a **Content Plan / Checklist** from the Report IR: every abnormal test, every critical value, every follow-up recommendation, and every medical jargon term.
   - Generate the explanation in small, structured steps (or per finding group) rather than one giant unstructured prompt. Small models stay far more faithful on short, grounded generation calls.

6. **Verify-Before-Show Gate (6 Checks + Safe Fallback)**
   - **Numeric consistency (rule):** Every number & unit in the generated text must exist in the Report IR.
   - **Coverage / omission check (rule + fuzzy/embedding match):** 100% of abnormal items, critical items, and recommendations in the plan must appear in the output.
   - **Faithfulness (local NLI):** Split output into sentences/claims; verify entailment against `(Report IR + retrieved MedlinePlus/NCI passages)` using a small local DeBERTa-v3 NLI model.
   - **Certainty preservation (rule + medspaCy ConText):** Hedged findings (`"possible"`, `"cannot be excluded"`, `"suspicious for"`) must not silently become definitive diagnoses.
   - **Clinical scope filter (rule + classifier):** Block unsolicited diagnoses, prognoses, or medication/dosage changes.
   - **Readability (`textstat`):** Target Grade 6–8 (FKGL/SMOG).
   - **Retry loop:** On failure, feed the exact failure reason back to the writer (max **2 retries**). If still failing—or on a life-threatening critical value—render the **Safe Fallback**: a verified structured table + plain-language MedlinePlus glossary + clear prompt to contact a clinician promptly.

7. **Quota-Proofing Free APIs**
   - Wrap all LLM calls in `diskcache` keyed by `(model, system_prompt, user_prompt, schema_hash)` so repeated test runs cost **0 API requests**.
   - Wrap remote calls in `tenacity` exponential backoff for HTTP `429` errors.

---

## 6. System Architecture

```mermaid
flowchart TD
    U["Patient / User uploads report (PDF, image, or text)"] --> P["1. Hybrid Parser (pypdfium2 -> Docling / PaddleOCR)"]
    P --> PII["2. Local PII Scrubbing (Microsoft Presidio)"]
    PII --> CLS["3. Report Type Classifier (Lab / Radiology / Discharge / etc.)"]
    CLS --> EXT["4. Schema-Constrained Extraction -> Report IR (Pydantic)"]
    EXT --> RUL["5a. Deterministic Rules (pint units, printed ranges, critical flags, OCR cross-check)"]
    EXT --> TRM["5b. Terminology & Certainty (LOINC/UMLS, medspaCy ConText)"]
    TRM --> RET["6. Concept-Anchored Hybrid RAG (BM25 + MedCPT -> RRF -> Cross-Encoder)"]
    KB[("Local Qdrant KB (MedlinePlus XML/Connect, NCI, CHV)")] --> RET
    RUL --> PLN["7. Deterministic Planner (Checklist + Safety Router)"]
    TRM --> PLN
    PLN --> WRT["8. Plain-Language Writer LLM (Citations + Layered Structure)"]
    RET --> WRT
    WRT --> VER{"9. Verify-Before-Show Gate (Numbers, Coverage, NLI, Certainty, Scope, Readability)"}
    VER -- "Fail (retry <= 2 with specific feedback)" --> WRT
    VER -- "Pass" --> OUT["10. Patient View (Summary, Results, Glossary, Doctor Questions, Source Highlights)"]
    VER -- "Repeated fail or Critical Alert" --> FB["Safe Fallback Table + MedlinePlus Glossary + Contact Doctor Prompt"]
    RTR["LiteLLM Router + diskcache (Default: Local Ollama; Cloud APIs blocked unless synthetic/public)"] -.-> CLS
    RTR -.-> EXT
    RTR -.-> WRT
```

---

## 7. Recommended Repository Structure

```text
medsumm/
├── app/
│   └── streamlit_app.py        # Upload, side-by-side PDF highlight view, layered output
├── src/medsumm/
│   ├── config.py               # Pydantic Settings (.env loader)
│   ├── ingest/
│   │   ├── pdf_text.py         # pypdfium2 fast-path + bbox extraction
│   │   └── ocr_docling.py      # Docling TableFormer + RapidOCR / PaddleOCR fallback
│   ├── privacy/
│   │   ├── presidio_filter.py  # Local PII scrubbing
│   │   └── data_class.py       # DataClass enum & cloud-routing policy
│   ├── extract/
│   │   ├── schemas.py          # Pydantic Report IR (LabResult, Finding, ReportIR)
│   │   ├── classifier.py       # Report-type router
│   │   └── extractor.py        # Schema-constrained LLM extraction
│   ├── rules/
│   │   ├── units.py            # pint unit normalization
│   │   ├── ranges.py           # Printed range parser + flag computation + OCR cross-check
│   │   └── critical_values.yaml
│   ├── terms/
│   │   ├── loinc_match.py      # LOINC table + Indian lab alias map + rapidfuzz
│   │   ├── umls_link.py        # scispaCy / UMLS / CHV linker
│   │   └── certainty.py        # medspaCy ConText negation & hedge tagging
│   ├── kb/
│   │   ├── build_kb.py         # Parse, chunk by concept, embed (MedCPT), upsert Qdrant
│   │   └── sources/            # medlineplus_xml.py, medlineplus_connect.py, nci_api.py
│   ├── retrieve/
│   │   ├── hybrid.py           # BM25 + MedCPT dense + RRF
│   │   └── rerank.py           # MedCPT cross-encoder
│   ├── generate/
│   │   ├── planner.py          # Deterministic checklist + safety router
│   │   ├── writer.py           # Per-section plain-language generation with citations
│   │   └── prompts/
│   ├── verify/
│   │   ├── numbers.py
│   │   ├── coverage.py
│   │   ├── nli.py
│   │   ├── certainty.py
│   │   ├── scope.py
│   │   └── readability.py
│   ├── llm/
│   │   ├── router.py           # LiteLLM wrapper + data-class guard + tenacity backoff
│   │   └── cache.py            # diskcache / SQLite prompt cache
│   └── pipeline.py             # LangGraph end-to-end graph
├── data/                       # .gitignored (synthetic/, raw/, kb_raw/, qdrant/)
├── eval/
│   ├── synthetic_gen.py        # Synthetic Indian & US lab PDF generator with ground truth
│   ├── run_eval.py             # B1/B2 vs. full pipeline ablation runner
│   └── reports/
├── notebooks/kaggle/           # 27B baselines, batch judging, optional Unsloth QLoRA
├── tests/
├── docs/
│   ├── research_report.md
│   └── zero_cost_build_plan.md
├── LICENSES.md                 # Attribution & licence log (MedlinePlus, LOINC, UMLS, MedGemma)
├── .env.example
└── pyproject.toml
```

---

## 8. Step-by-Step Build Plan (10-Week MVP → Research Expansion)

Build **Blood/Lab Reports end-to-end first (Weeks 0–10)**. Lab reports are structured, easiest to verify deterministically, and represent the highest-volume patient need. Once the lab MVP passes all automated checks, expand to radiology, discharge summaries, pathology, and Hindi support.

```mermaid
flowchart LR
    W0["Week 0: Setup, Keys & Models"] --> W1["Weeks 1-2: Synthetic Data & Parsing"]
    W1 --> W2["Weeks 3-4: Extraction, Rules & LOINC"]
    W2 --> W3["Weeks 5-6: Local KB & Hybrid RAG"]
    W3 --> W4["Weeks 7-8: Planner, Writer & Verifier"]
    W4 --> W5["Weeks 9-10: UI, Eval & HF Demo"]
    W5 --> W6["Weeks 11+: Radiology, Discharge, Hindi, Paper"]
```

### Week 0 — Environment, Accounts & Smoke Tests (2–3 days)
- **Apply for the UMLS licence immediately** (longest approval wait). Create free Hugging Face, LOINC, Google AI Studio, Groq (optional), Kaggle, and GitHub accounts. Accept the MedGemma HAI-DEF terms on Hugging Face.
- Install `uv`, create the Python 3.12 virtual environment, scaffold `medsumm/`, and commit `.gitignore` + `.env.example` + `LICENSES.md`.
- Start Ollama and pull local starter models (verify exact tags at pull time):
  - `ollama pull qwen3:4b`
  - `ollama pull gemma3:4b`
  - Pull a community-quantized **MedGemma 4B GGUF** from a trusted Hugging Face repo (e.g., Unsloth / bartowski) via Ollama `hf.co/...` or a custom `Modelfile`.
- Build `llm/router.py` (with `data_class` privacy guard + `diskcache`) and `config.py`.
- **Exit Criterion:** `pytest tests/test_router.py` passes — confirms Ollama responds locally, Gemini responds for `synthetic` data, and attempting to route `private_real` data to Gemini raises `PermissionError`.

### Weeks 1–2 — Synthetic Lab Dataset & Hybrid Parsing
- Write `eval/synthetic_gen.py` (using **Synthea** + ReportLab/WeasyPrint HTML-to-PDF) to generate **40–50 realistic lab reports** with **exact JSON ground truth**:
  - Panels: CBC, Liver Function (LFT), Kidney Function (KFT), Lipid Profile, Thyroid (TSH/T3/T4), HbA1c/Glucose.
  - Include **Indian lab layouts** (common aliases like `SGPT`, `SGOT`, `Sr. Creatinine`, multi-column tables) and stress cases: scanned/rotated/slightly blurred PDFs, `<0.5` / `>100` comparators, missing reference ranges, and alternate units (`mmol/L` vs `mg/dL`).
- Implement `ingest/pdf_text.py` (`pypdfium2`), `ingest/ocr_docling.py` (Docling + RapidOCR, PaddleOCR fallback), and `privacy/presidio_filter.py`.
- **Exit Criterion:** Automated test verifies **≥95% exact match** on test values, units, and reference ranges across clean synthetic PDFs and **≥90%** on degraded synthetic scans, with synthetic PII stripped.

### Weeks 3–4 — Structured Extraction, Deterministic Rules & LOINC Matching
- Implement `extract/schemas.py` (`LabResult`, `ReportIR`) and `extract/extractor.py` using Ollama JSON-schema output (`qwen3:4b`); benchmark extraction accuracy against Gemini Flash on synthetic data.
- Implement `rules/units.py` (`pint`), `rules/ranges.py` (handles ranges like `3.5 - 5.1`, `< 200`, `>= 60`, sex/age split ranges), `rules/critical_values.yaml`, and the **printed-flag vs. computed-flag OCR cross-check**.
- Download the free LOINC table; build `terms/loinc_match.py` with a curated alias dictionary (e.g., `SGPT -> Alanine aminotransferase [LOINC 1742-6]`) + `rapidfuzz` fallback.
- **Exit Criterion:** On synthetic ground truth: field-level extraction **F1 ≥ 0.95**, deterministic lab-flag accuracy **= 100%** on correctly parsed rows, and OCR mismatch alerts trigger reliably on deliberately corrupted test cases.

### Weeks 5–6 — Trusted Local Knowledge Base & Concept-Anchored RAG
- Ingest free authoritative sources into `data/kb_raw/` (recording `source`, `url`, `date`, and `licence` for every document):
  - **MedlinePlus Health Topics bulk XML** (`medlineplus.gov/xml.html`)
  - **MedlinePlus Connect** cached JSON/XML responses for top ~150 common LOINC lab codes
  - **NCI Dictionary** glossary entries (for pathology/oncology prep) + **Consumer Health Vocabulary (CHV)** synonyms (once UMLS approval arrives)
- Chunk **by medical concept** (one test/topic or logical subsection per chunk — never blind fixed-character splits across unrelated topics).
- Embed locally using `ncbi/MedCPT-Article-Encoder` into **Qdrant local mode**; build a matching `bm25s` index.
- Implement `retrieve/hybrid.py` (`MedCPT-Query-Encoder` + BM25 + RRF) and `retrieve/rerank.py` (`MedCPT-Cross-Encoder`).
- Create a **100-query retrieval benchmark** (abbreviations, Indian lab names, lay symptoms → expected MedlinePlus concept).
- **Exit Criterion:** Hybrid + rerank achieves **Recall@3 ≥ 0.90** and beats dense-only and BM25-only baselines on the 100-query benchmark.

### Weeks 7–8 — Plan-Then-Write, Verifier Gate & LangGraph Loop
- Implement `generate/planner.py` (builds mandatory checklist + applies safety router triggers from [research_report.md §8.3](research_report.md)) and `generate/writer.py` (generates layered patient output: *At a glance*, *Your results explained [abnormal first]*, *Words you may see*, *Questions to ask your doctor*, *When to seek care*, *Educational disclaimer*).
- Implement all 6 modules in `verify/` (`numbers`, `coverage`, `nli` via local DeBERTa-v3 MNLI, `certainty`, `scope`, `readability`).
- Connect the end-to-end graph in `pipeline.py` using **LangGraph** (with max 2 feedback-guided retries → Safe Fallback).
- Enable local **Arize Phoenix** tracing to inspect every prompt, retrieved passage, and verifier rejection.
- **Exit Criterion:** On the 40–50 synthetic lab reports: **0 numeric errors**, **0 missed abnormal/critical findings**, **0 unsafe scope violations**, and mean Flesch-Kincaid Grade Level **≤ 8.0**.

### Weeks 9–10 — Interactive UI, Ablation Eval & Free Public Demo
- Build `app/streamlit_app.py`: PDF/image upload, side-by-side layout (source report with page/box highlights on the left, layered patient explanation with clickable citations on the right), plus a prominent educational disclaimer.
- Write `eval/run_eval.py` comparing **B1 (plain prompt)**, **B2 (naive whole-report RAG)**, **S1 (+ rules)**, **S2 (+ concept-anchored RAG)**, **S3 (+ plan-then-write)**, and **S4 (full verified pipeline)** on the synthetic gold set.
- Run a **Kaggle notebook** comparing local 4B/8B models against a 27B open model (e.g., MedGemma 27B / Qwen3 32B) on the exact same synthetic benchmark.
- Deploy a **synthetic-demo-only** version on **Hugging Face Spaces (CPU Basic, 16 GB RAM)** with `GEMINI_API_KEY` / `GROQ_API_KEY` stored as Space Secrets (no real-patient uploads on the public demo).
- **Exit Criterion:** Live public HF Spaces URL working end-to-end on sample reports + reproducible Markdown/CSV ablation table generated by `eval/run_eval.py`.

### Weeks 11+ — Multi-Report Expansion, Hindi & Research Paper
1. **Radiology reports:** Add `Open-i` and `BioLaySumm 2025` open datasets + `medspaCy` ConText certainty preservation tests.
2. **Discharge summaries & pathology:** Apply for PhysioNet credentialing (MIMIC-IV-Note — **local models only**).
3. **Hindi / Indian-language support:** Add `BGE-M3` multilingual retrieval + post-verification translation via **IndicTrans2** (or multilingual Qwen3), with bilingual review.
4. **Optional QLoRA fine-tuning:** Fine-tune a 4B model on Kaggle (Unsloth + BioLaySumm/PLABA pairs) to measure small fine-tuned vs. large prompted performance.
5. **Clinician evaluation & paper:** Blinded physician/medical-student review of 30–50 outputs (free via Google Forms + PEMAT rubric) and manuscript drafting per [research_report.md §11–§13](research_report.md).

---

## 9. Zero-Cost Evaluation Playbook

| Evaluation Dimension | `$0` Tool / Method |
|---|---|
| **OCR & extraction accuracy** | Automated `pytest` exact match & field-level F1 against your synthetic generator's ground truth |
| **Lab-flag & critical-value accuracy** | 100% deterministic comparison against ground-truth flags + mutated edge-case tests |
| **Retrieval quality** | `Recall@k`, `MRR`, and `nDCG@5` on your 100-query medical concept test set |
| **Faithfulness & hallucinations** | Local NLI model (`DeBERTa-v3` MNLI) + LLM-as-a-Judge (Gemini free tier on synthetic data; 27B model on Kaggle for private/MIMIC data) |
| **Omissions & certainty** | Checklist coverage rate, Severity-Weighted Omission Rate (`SWOR`), and hedge-preservation test suite |
| **Readability** | `textstat` (FKGL, SMOG) + medical-jargon token ratio |
| **Human clinician pilot** | 30–50 blinded reports scored by doctor friends / medical residents using a free Google Form based on **PEMAT** + clinical safety rubric |

---

## 10. Free-Tier Traps & Licensing Checklist

- [ ] **Google AI Studio:** Never link a Google Cloud billing account to the API project.
- [ ] **OpenRouter:** Ignore the "`$10` deposit for 1,000 free requests/day" upgrade.
- [ ] **Cloud Vector DBs:** Don't rely on free Qdrant Cloud / Supabase / Pinecone clusters (inactivity pausing/deletion) — keep Qdrant local.
- [ ] **Retired / Paywalled Free Tiers:** Skip GitHub Models (retired), HF Inference Providers (`$0` free credits), and Mistral API (often requires prepaid credits).
- [ ] **Kaggle / Colab:** Save datasets, eval outputs, and LoRA adapters continuously to Kaggle Datasets or Google Drive so session timeouts don't wipe progress.
- [ ] **Rate Limits:** Always cache LLM responses locally and run heavy sweeps on local Ollama or Kaggle rather than hammering 10–20 RPM cloud endpoints.
- [ ] **Secrets Hygiene:** Keep `.env` and `data/` in `.gitignore`; use HF Space Secrets / GitHub Actions Secrets for keys.
- [ ] **Licences (`LICENSES.md`):**
  - Prefer `pypdfium2` (Apache/BSD) over PyMuPDF (AGPL) if you ever want permissive-only licensing.
  - Attribute **MedlinePlus** and verify per-page reuse rights (some embedded third-party items on MedlinePlus have separate copyright).
  - Respect **LOINC**, **UMLS**, **MedGemma (HAI-DEF)**, and **PhysioNet (MIMIC)** terms of use.

---

## 11. Uncertainties & Items to Verify Before Coding

1. **Live free-tier rate limits:** Gemini, Groq, OpenRouter, and Kaggle quotas fluctuate frequently; confirm live limits in each dashboard during Week 0.
2. **MedGemma Ollama tag:** Whether an official `ollama pull medgemma` tag exists is unverified — plan to pull a verified community GGUF from Hugging Face after accepting Google's HAI-DEF licence.
3. **Python 3.14 package wheels:** Wheel compatibility for `torch`, `spacy`, `scispacy`, and `docling` on Python 3.14 was not tested — using Python 3.12 via `uv` avoids build friction.
4. **PhysioNet MIMIC + LLM policy:** Verify the exact current wording of the PhysioNet Data Use Agreement and responsible-use guidance before downloading or processing MIMIC data (assume strict local-only execution).
5. **Knowledge-base redistribution:** Before publishing any bundled KB or HF Space repo, check redistribution terms for each MedlinePlus, NCI, LOINC, and UMLS/CHV artifact (when in doubt, ship build scripts rather than redistributing raw licensed files).
