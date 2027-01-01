# Medibrief AI — Licences, Attribution & Data Terms Log

This file tracks all third-party libraries, models, APIs, vocabularies, and public medical knowledge sources used by **Medibrief AI** to ensure full licence compliance and proper attribution.

## Software & Infrastructure Libraries

| Component | Licence | Usage Notes |
|---|---|---|
| Python 3.12 / `uv` | PSF / Apache-2.0 / MIT | Core runtime and environment management. |
| Pydantic v2 / `pydantic-settings` | MIT | Report IR schemas and typed configuration (`SecretStr`). |
| `httpx` | BSD-3-Clause | HTTP client for NVIDIA NIM OpenAI-compatible API. |
| `diskcache` | Apache-2.0 | Prompt-hash caching strictly for `SYNTHETIC` and `PUBLIC` workloads. |
| Streamlit | Apache-2.0 | Minimal conversational user interface (Milestone 5). |
| LangGraph | MIT | Two-phase stateful orchestration (`Plan -> Write -> Verify`). |
| Qdrant (Local Mode) | Apache-2.0 | Embedded local vector index (`./data/qdrant`). |
| `bm25s` | MIT | Local lexical BM25 index (`./data/bm25`). |
| `defusedxml` / `beautifulsoup4` | PSF / MIT | Safe XML parsing of MedlinePlus Health Topics distributions and HTML-to-text cleaning (`src/medibrief/kb/`). |
| `torch` / `transformers` / `sentencepiece` | BSD-3-Clause / Apache-2.0 | Local CPU inference for non-LLM biomedical embeddings (`MedCPT`), cross-encoder reranking, and `DeBERTa-v3` MNLI verification. |
| SQLAlchemy 2.0 / `psycopg` / `alembic` | MIT / LGPL-3.0 / MIT | Local persistence ORM, PostgreSQL 16 driver, and SQLite test adapter (`src/medibrief/storage/`). |
| PostgreSQL 16 | PostgreSQL Licence | Local containerized application persistence (`127.0.0.1:5432`). |
| `pypdfium2` | Apache-2.0 / BSD-3-Clause | Preferred over AGPL `PyMuPDF` for permissive native PDF text + bbox extraction. |
| Docling / `onnxruntime` | MIT | TableFormer + RapidOCR ONNX document layout and table parsing on local CPU. |
| PaddleOCR / PaddlePaddle | Apache-2.0 | Fallback OCR engine (`PP-OCRv5_mobile`, CPU) for skewed/degraded scans. |
| ReportLab / Pillow | BSD / MIT-CMU | Permissive synthetic lab PDF rendering and degraded-scan image synthesis (`eval/synthetic_gen.py`). |
| Microsoft Presidio / spaCy (`en_core_web_sm`) | MIT | Local CPU PII de-identification with 50+ term Medical Allowlist and US/Indian recognizers. |
| `pint` / `rapidfuzz` / `textstat` | BSD / MIT / MIT | Deterministic unit conversion, alias matching, readability checks. |
| `scispaCy` / `medspaCy` | Apache-2.0 / MIT | Clinical NLP and ConText negation/hedging detection. |
| Arize Phoenix (optional) | Elastic-2.0 | Local loopback-only trace inspection (PII & secret scrubbed). |

## AI Provider, Hosted Models & Non-LLM Local Models

| Component | Licence / Terms | Data Policy & Usage Scope |
|---|---|---|
| **NVIDIA NIM API Catalog** (`build.nvidia.com` / `integrate.api.nvidia.com/v1`) | **NVIDIA API Trial Terms of Service** (free developer exploration, prototyping, academic research & demonstration only; **commercial and production deployment prohibited**; dynamic per-model rate limits, typically ~40 RPM, no free-tier limit increases) | **Sole LLM provider.** Free trial endpoints carry **no HIPAA BAA, Cloud DPA, or Zero Data Retention (ZDR)** and default terms allow NVIDIA to use inputs/outputs for product/model improvement. Permitted **strictly** for **`SYNTHETIC`** and **`PUBLIC`** datasets; **`PRIVATE_REAL`** and **`CREDENTIALED`** data are permanently hard-blocked. |
| **`nvidia/nemotron-3-ultra-550b-a55b`** (approved classification, planning & writer model) | Open weights under **OpenMDW License Agreement v1.1**; hosted endpoint subject to NVIDIA API Trial Terms above | Verified live (`SYNTHETIC` only on hosted trial endpoint). |
| **`poolside/laguna-xs-2.1`** (approved fast non-thinking extraction model) | Model licence on NVIDIA API Catalog + NVIDIA API Trial Terms when invoked via `integrate.api.nvidia.com/v1` | Verified live (`SYNTHETIC` only on hosted trial endpoint). |
| **MedCPT Encoders & Cross-Encoder** | NCBI / Public Domain | Local CPU biomedical embeddings and reranking (non-LLM RAG retrieval). |
| **DeBERTa-v3 MNLI** (`cross-encoder/nli-deberta-v3-small`) | Apache-2.0 / MIT | Local CPU 3-class natural language inference faithfulness verifier (`src/medibrief/verify/nli.py`, non-LLM, offline-first cache). |

## Medical Knowledge Sources & Clinical Datasets

| Source | Licence / Terms | Attribution & Redistribution Rule |
|---|---|---|
| **MedlinePlus** (XML & Connect API) | U.S. NLM Public Domain (check embedded third-party content per page) | Attribute MedlinePlus / U.S. National Library of Medicine; `medibrief.kb.medlineplus` caches raw XML/JSON and chunks strictly into `.gitignored` `./data/kb/` rather than redistributing raw pages in Git. |
| **NCI Dictionary of Cancer Terms** | U.S. National Cancer Institute Public Glossary API v1 | Attribute National Cancer Institute; cached locally in `.gitignored` `./data/kb/`; per-term revision dates are not provided by the v1 API and are stored honestly as `None`. |
| **LOINC** | LOINC Licence (free registration) | Attribute Regenstrief Institute / LOINC; optional runtime loader for user-supplied `LoincTableCore.csv`; raw LOINC CSV tables are never redistributed in Git. |
| **UMLS / SNOMED CT / CHV** | UMLS Metathesaurus Licence (free registration) | Registered licence required for official UMLS/CHV flatfiles (`load_official_chv_flatfile()`, `source_id="umls-chv"`, never committed to Git). When absent, `build_open_chv_aligned_documents()` provides a transparently attributed Medibrief open consumer-clinical synonym lexicon (`source_id="medibrief-chv-open"`). |
| **PhysioNet MIMIC-IV-Note / MIMIC-CXR** *(Restricted)* | PhysioNet Credentialed Health Data DUA | `DataClass.CREDENTIALED` — strictly prohibited from NVIDIA NIM cloud endpoints. |
