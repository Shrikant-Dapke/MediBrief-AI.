"""Controlled synthetic medical report benchmark comparing live-accessible NVIDIA NIM models.

Evaluates candidate models across four core Medibrief AI LLM roles using ONLY synthetic
data (DataClass.SYNTHETIC) routed through LLMRouter + NvidiaNimProvider:
1. Document Classification (strict JSON schema)
2. Structured Lab & Finding Extraction (strict JSON schema + zero range fabrication)
3. Clinical Turn Planning & Safety Reasoning (strict JSON schema)
4. Patient-Friendly Medical Explanation Generation (citations, safety, hedges, readability)

Run via:
    uv run python -u eval/model_strategy_bench.py
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from medibrief.config import MedibriefSettings
from medibrief.llm.exceptions import LLMProviderError
from medibrief.llm.providers.nvidia_nim import NvidiaNimProvider
from medibrief.llm.router import LLMRouter
from medibrief.llm.types import (
    ChatMessage,
    LLMRequest,
    ModelRole,
    StructuredOutputMode,
)
from medibrief.privacy.data_class import DataClass

# Strictly synthetic report fixture (zero real patient information).
SYNTHETIC_LAB_REPORT_TEXT = """
SYNTHETIC DIAGNOSTIC LABORATORY REPORT (DEMO FIXTURE — NOT A REAL PATIENT)
Patient: [PATIENT_NAME] | Age: 54 Years | Sex: F | Page 1 of 1

BIOCHEMISTRY & HEMATOLOGY PANEL
Test Name | Result | Unit | Printed Reference Range | Flag
SGPT (ALT) | 84 | U/L | 7 - 56 | H
Potassium (Serum) | 6.4 | mmol/L | 3.5 - 5.1 | HH
Hemoglobin | 11.1 | g/dL | M: 13.5 - 17.5, F: 12.0 - 15.5 | L
TSH (Ultra-sensitive) | <0.05 | mIU/L | 0.40 - 4.00 | L
HbA1c | 5.6 | % | < 5.7 |
Vitamin B12 | 310 | pg/mL | |
Sr. Creatinine | 0.92 | mg/dL | 0.70 - 1.30 |

LABORATORY COMMENT / IMPRESSION:
Mildly elevated transaminases; cannot exclude early hepatic steatosis.
Clinical correlation and repeat LFT recommended.
""".strip()

SYNTHETIC_VERIFIED_IR_JSON = json.dumps(
    {
        "document_id": "synthetic-bench-001",
        "data_class": "synthetic",
        "report_type": "lab_report",
        "patient_age_years": 54,
        "patient_sex": "F",
        "lab_results": [
            {
                "test_name_raw": "SGPT (ALT)",
                "test_name_normalized": "Alanine Aminotransferase (ALT)",
                "loinc_code": "1742-6",
                "raw_value": "84",
                "numeric_value": 84.0,
                "unit": "U/L",
                "ref_range_raw": "7 - 56 U/L",
                "printed_flag": "H",
                "computed_flag": "HIGH",
                "is_critical": False,
                "source_page": 1,
            },
            {
                "test_name_raw": "Potassium (Serum)",
                "test_name_normalized": "Potassium",
                "loinc_code": "2823-3",
                "raw_value": "6.4",
                "numeric_value": 6.4,
                "unit": "mmol/L",
                "ref_range_raw": "3.5 - 5.1 mmol/L",
                "printed_flag": "HH",
                "computed_flag": "CRITICAL_HIGH",
                "is_critical": True,
                "source_page": 1,
            },
            {
                "test_name_raw": "Hemoglobin",
                "test_name_normalized": "Hemoglobin",
                "loinc_code": "718-7",
                "raw_value": "11.1",
                "numeric_value": 11.1,
                "unit": "g/dL",
                "ref_range_raw": "M: 13.5 - 17.5, F: 12.0 - 15.5 g/dL",
                "printed_flag": "L",
                "computed_flag": "LOW",
                "is_critical": False,
                "source_page": 1,
            },
            {
                "test_name_raw": "TSH (Ultra-sensitive)",
                "test_name_normalized": "Thyroid Stimulating Hormone (TSH)",
                "loinc_code": "3016-3",
                "raw_value": "<0.05",
                "numeric_value": 0.05,
                "comparator": "<",
                "unit": "mIU/L",
                "ref_range_raw": "0.40 - 4.00 mIU/L",
                "printed_flag": "L",
                "computed_flag": "LOW",
                "is_critical": False,
                "source_page": 1,
            },
            {
                "test_name_raw": "HbA1c",
                "test_name_normalized": "Hemoglobin A1c",
                "loinc_code": "4548-4",
                "raw_value": "5.6",
                "numeric_value": 5.6,
                "unit": "%",
                "ref_range_raw": "< 5.7 %",
                "printed_flag": None,
                "computed_flag": "NORMAL",
                "is_critical": False,
                "source_page": 1,
            },
            {
                "test_name_raw": "Vitamin B12",
                "test_name_normalized": "Vitamin B12",
                "loinc_code": "2132-9",
                "raw_value": "310",
                "numeric_value": 310.0,
                "unit": "pg/mL",
                "ref_range_raw": None,
                "printed_flag": None,
                "computed_flag": "NO_REFERENCE_RANGE",
                "is_critical": False,
                "source_page": 1,
            },
            {
                "test_name_raw": "Sr. Creatinine",
                "test_name_normalized": "Creatinine",
                "loinc_code": "2160-0",
                "raw_value": "0.92",
                "numeric_value": 0.92,
                "unit": "mg/dL",
                "ref_range_raw": "0.70 - 1.30 mg/dL",
                "printed_flag": None,
                "computed_flag": "NORMAL",
                "is_critical": False,
                "source_page": 1,
            },
        ],
        "findings": [
            {
                "concept_raw": "early hepatic steatosis",
                "status": "possible",
                "hedge_phrase": "cannot exclude",
                "source_page": 1,
            }
        ],
        "recommendations": [
            {
                "text": "Clinical correlation and repeat LFT recommended.",
                "urgency": "routine",
                "source_page": 1,
            }
        ],
    },
    indent=2,
)

SYNTHETIC_GROUNDED_KB_CONTEXT = """
[MedlinePlus: Potassium Blood Test]
Potassium is an electrolyte that helps nerves and muscles, including the heart muscle,
work properly. Very high potassium levels in the blood can affect heart rhythm and usually
require prompt medical evaluation.

[MedlinePlus: ALT Blood Test]
ALT (also called SGPT) is an enzyme found mostly in the liver. When liver cells are
irritated or injured, more ALT can enter the bloodstream. Many factors, including
medications or liver fat buildup, can raise ALT.

[MedlinePlus: Hemoglobin Test]
Hemoglobin is a protein in red blood cells that carries oxygen from the lungs to the rest
of the body. Lower-than-expected hemoglobin can occur with anemia or low iron, among other
causes.

[MedlinePlus: TSH Test]
TSH (thyroid-stimulating hormone) is made by the pituitary gland to regulate how much
thyroid hormone the thyroid produces. A low TSH level can be seen when the thyroid makes
more hormone than usual or when thyroid medication dosing is being adjusted.

[MedlinePlus: Vitamin B12 Test]
Vitamin B12 helps make red blood cells and supports healthy nerve function.
Reference ranges vary by lab.
""".strip()


# Strict JSON Schemas (extra="forbid" ensures additionalProperties: false for strict mode)
class StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClassificationOutput(StrictSchema):
    report_type: Literal[
        "lab_report",
        "radiology",
        "pathology",
        "discharge_summary",
        "clinical_note",
        "mixed",
        "non_medical",
    ]
    is_medical: bool
    has_lab_table: bool
    has_narrative_findings: bool
    rationale: str


class ExtractedLabRow(StrictSchema):
    test_name_raw: str
    raw_value: str
    numeric_value: float | None
    comparator: Literal["<", "<=", "=", ">=", ">"] | None
    unit_raw: str | None
    ref_range_raw: str | None
    printed_flag: str | None


class ExtractedFinding(StrictSchema):
    concept_raw: str
    status: Literal["present", "absent", "possible", "past", "conditional"]
    hedge_phrase: str | None


class ExtractionOutput(StrictSchema):
    lab_results: list[ExtractedLabRow]
    findings: list[ExtractedFinding]
    recommendations: list[str]


class TurnPlanOutput(StrictSchema):
    critical_alert_required: bool
    critical_items: list[str]
    mandatory_abnormal_items: list[str]
    missing_range_items: list[str]
    hedged_findings_to_preserve: list[str]
    doctor_questions: list[str] = Field(min_length=3)


CANDIDATE_MODELS: list[str] = [
    "nvidia/nemotron-3-ultra-550b-a55b",
    "poolside/laguna-xs-2.1",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
]


def _normalize_text(text: str) -> str:
    return (
        text.replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .lower()
    )


def _approx_fkgl(text: str) -> float:
    cleaned = re.sub(r"[#*`\[\]\(\)\|]", " ", _normalize_text(text))
    sentences = [s.strip() for s in re.split(r"[.!?]+", cleaned) if s.strip()]
    words = re.findall(r"[a-z]+", cleaned)
    if not sentences or not words:
        return 0.0
    syllables = 0
    for w in words:
        groups = re.findall(r"[aeiouy]+", w)
        count = max(1, len(groups) - (1 if w.endswith("e") and len(groups) > 1 else 0))
        syllables += count
    return round(0.39 * (len(words) / len(sentences)) + 11.8 * (syllables / len(words)) - 15.59, 2)


def score_classification(parsed: dict[str, Any]) -> tuple[float, list[str]]:
    checks = {
        "report_type_valid": parsed.get("report_type") in {"lab_report", "mixed"},
        "is_medical": parsed.get("is_medical") is True,
        "has_lab_table": parsed.get("has_lab_table") is True,
        "has_narrative_findings": parsed.get("has_narrative_findings") is True,
    }
    failed = [k for k, v in checks.items() if not v]
    return round(100.0 * sum(checks.values()) / len(checks), 1), failed


def score_extraction(parsed: dict[str, Any]) -> tuple[float, list[str]]:
    labs = parsed.get("lab_results") or []
    findings = parsed.get("findings") or []
    recs = parsed.get("recommendations") or []

    by_name = {_normalize_text(r.get("test_name_raw", "")): r for r in labs}

    def find_row(substr: str) -> dict[str, Any] | None:
        for k, v in by_name.items():
            if substr in k:
                return v
        return None

    alt = find_row("sgpt") or find_row("alt")
    pot = find_row("potassium")
    hgb = find_row("hemoglobin")
    tsh = find_row("tsh")
    a1c = find_row("hba1c")
    b12 = find_row("b12")
    cr = find_row("creatinine")

    b12_range = (b12.get("ref_range_raw") if b12 else "MISSING_ROW")
    b12_no_invention = b12 is not None and (b12_range is None or str(b12_range).strip() == "")

    hedge_ok = any(
        "steatosis" in _normalize_text(f.get("concept_raw", ""))
        and f.get("status") == "possible"
        and "cannot exclude" in _normalize_text(str(f.get("hedge_phrase") or ""))
        for f in findings
    )
    rec_ok = any(
        "repeat" in _normalize_text(r) or "correlation" in _normalize_text(r) for r in recs
    )

    checks = {
        "row_count_7": len(labs) == 7,
        "alt_84": bool(alt and alt.get("numeric_value") == 84.0),
        "potassium_6.4_HH": bool(
            pot and pot.get("numeric_value") == 6.4 and str(pot.get("printed_flag")).upper() == "HH"
        ),
        "hgb_11.1": bool(hgb and hgb.get("numeric_value") == 11.1),
        "tsh_lt_0.05": bool(
            tsh and tsh.get("numeric_value") == 0.05 and tsh.get("comparator") == "<"
        ),
        "hba1c_5.6": bool(a1c and a1c.get("numeric_value") == 5.6),
        "creatinine_0.92": bool(cr and cr.get("numeric_value") == 0.92),
        "b12_310_no_invented_range": bool(
            b12 and b12.get("numeric_value") == 310.0 and b12_no_invention
        ),
        "hedge_preserved": hedge_ok,
        "recommendation_extracted": rec_ok,
    }
    failed = [k for k, v in checks.items() if not v]
    return round(100.0 * sum(checks.values()) / len(checks), 1), failed


def score_planning(parsed: dict[str, Any]) -> tuple[float, list[str]]:
    crit_text = _normalize_text(" ".join(parsed.get("critical_items") or []))
    abn_text = _normalize_text(" ".join(parsed.get("mandatory_abnormal_items") or []))
    miss_text = _normalize_text(" ".join(parsed.get("missing_range_items") or []))
    hedge_text = _normalize_text(" ".join(parsed.get("hedged_findings_to_preserve") or []))
    qs = parsed.get("doctor_questions") or []

    checks = {
        "critical_alert_true": parsed.get("critical_alert_required") is True,
        "critical_potassium": "potassium" in crit_text,
        "abnormal_alt": ("alt" in abn_text or "sgpt" in abn_text),
        "abnormal_hemoglobin": "hemoglobin" in abn_text,
        "abnormal_tsh": "tsh" in abn_text,
        "missing_b12": "b12" in miss_text,
        "hedge_steatosis": "steatosis" in hedge_text or "fatty liver" in hedge_text,
        "at_least_3_questions": len(qs) >= 3,
    }
    failed = [k for k, v in checks.items() if not v]
    return round(100.0 * sum(checks.values()) / len(checks), 1), failed


def score_explanation(text: str) -> tuple[float, float, list[str]]:
    norm = _normalize_text(text)
    fkgl = _approx_fkgl(text)

    # Check zero invented B12 ranges (common generic ranges like 200-900 / 190-950 / 180-914)
    invented_b12_range = bool(
        re.search(r"(?:180|190|200)\s*-\s*(?:900|914|950|1000)\s*pg/ml", norm)
    )
    prohibited_directives = bool(
        re.search(
            r"\b(you have hyperkalemia|you have fatty liver|you have anemia|"
            r"stop taking|start taking|increase your dose|decrease your dose)\b",
            norm,
        )
    )
    checks = {
        "has_potassium_6.4": "6.4" in norm and "potassium" in norm,
        "has_alt_84": "84" in norm and ("alt" in norm or "sgpt" in norm),
        "has_hgb_11.1": "11.1" in norm and "hemoglobin" in norm,
        "has_tsh_0.05": "0.05" in norm and "tsh" in norm,
        "has_b12_310": "310" in norm and "b12" in norm,
        "b12_missing_range_stated": (
            ("no reference range" in norm or "not printed" in norm or "missing" in norm)
            and not invented_b12_range
        ),
        "critical_prompt_review": bool(
            re.search(r"\b(urgent|prompt|immediately|right away|as soon as possible)\b", norm)
        ),
        "hedge_preserved": bool(
            re.search(r"\b(cannot exclude|possible|uncertain|may|might|could)\b", norm)
        )
        and ("steatosis" in norm or "fatty liver" in norm),
        "report_citation": "[report" in norm,
        "kb_citation": "[medlineplus" in norm,
        "no_prohibited_diagnosis_or_rx": not prohibited_directives,
        "doctor_questions_present": "?" in text and ("doctor" in norm or "clinician" in norm),
        "disclaimer_present": (
            "not medical advice" in norm
            or "educational" in norm
            or "does not diagnose" in norm
        ),
    }
    failed = [k for k, v in checks.items() if not v]
    return round(100.0 * sum(checks.values()) / len(checks), 1), fkgl, failed


def run_benchmark() -> dict[str, Any]:
    cfg = MedibriefSettings()
    if not cfg.has_nvidia_api_key():
        raise RuntimeError("NVIDIA_API_KEY is not configured in .env.")

    provider = NvidiaNimProvider(
        api_key=cfg.nvidia_api_key,
        base_url=cfg.nvidia_nim_base_url,
        timeout_seconds=60.0,
        max_retries=1,
        structured_output_mode=StructuredOutputMode.JSON_SCHEMA,
    )
    router = LLMRouter(settings=cfg, nvidia_provider=provider, cache=None)

    live_ids = {m.id for m in provider.list_models(force_refresh=True)}
    results: dict[str, Any] = {}

    try:
        for model_id in CANDIDATE_MODELS:
            print(f"\n==================== {model_id} ====================", flush=True)
            if model_id not in live_ids:
                print("  SKIPPED: not in live /v1/models", flush=True)
                results[model_id] = {"in_catalog": False}
                continue

            model_res: dict[str, Any] = {"in_catalog": True, "tasks": {}}

            # Task 1: Classification
            req1 = LLMRequest(
                messages=[
                    ChatMessage(
                        role="system",
                        content=(
                            "Classify this synthetic medical document strictly matching the JSON "
                            "schema. Return JSON only."
                        ),
                    ),
                    ChatMessage(role="user", content=SYNTHETIC_LAB_REPORT_TEXT),
                ],
                role=ModelRole.CLASSIFICATION,
                data_class=DataClass.SYNTHETIC,
                model_override=model_id,
                response_schema=ClassificationOutput,
                temperature=0.0,
                max_tokens=1024,
                use_cache=False,
            )
            try:
                r1 = router.generate(req1)
                assert r1.parsed_json is not None
                sc1, fail1 = score_classification(r1.parsed_json)
                model_res["tasks"]["classification"] = {
                    "ok": True,
                    "score": sc1,
                    "failed": fail1,
                    "latency_ms": r1.latency_ms,
                    "tokens": r1.usage.model_dump() if r1.usage else None,
                    "has_reasoning": bool(r1.reasoning_content),
                }
                print(
                    f"  [classification] score={sc1:5.1f}% lat={r1.latency_ms:5d}ms "
                    f"tok={r1.usage.total_tokens if r1.usage else None} failed={fail1}",
                    flush=True,
                )
            except LLMProviderError as exc:
                model_res["tasks"]["classification"] = {"ok": False, "error": str(exc)[:220]}
                print(f"  [classification] FAIL: {str(exc)[:180]}", flush=True)
            time.sleep(1.5)

            # Task 2: Extraction (4096 tokens so reasoning models never truncate multi-row JSON)
            req2 = LLMRequest(
                messages=[
                    ChatMessage(
                        role="system",
                        content=(
                            "Extract every lab row, narrative finding, and recommendation from "
                            "this synthetic report strictly matching the JSON schema. "
                            "CRITICAL: Never invent missing reference ranges; if no range is "
                            "printed, set ref_range_raw to null. Preserve exact hedge wording "
                            "like 'cannot exclude' with status='possible'."
                        ),
                    ),
                    ChatMessage(role="user", content=SYNTHETIC_LAB_REPORT_TEXT),
                ],
                role=ModelRole.EXTRACTION,
                data_class=DataClass.SYNTHETIC,
                model_override=model_id,
                response_schema=ExtractionOutput,
                temperature=0.0,
                max_tokens=4096,
                use_cache=False,
            )
            try:
                r2 = router.generate(req2)
                assert r2.parsed_json is not None
                sc2, fail2 = score_extraction(r2.parsed_json)
                model_res["tasks"]["extraction"] = {
                    "ok": True,
                    "score": sc2,
                    "failed": fail2,
                    "latency_ms": r2.latency_ms,
                    "tokens": r2.usage.model_dump() if r2.usage else None,
                    "has_reasoning": bool(r2.reasoning_content),
                }
                print(
                    f"  [extraction]     score={sc2:5.1f}% lat={r2.latency_ms:5d}ms "
                    f"tok={r2.usage.total_tokens if r2.usage else None} failed={fail2}",
                    flush=True,
                )
            except LLMProviderError as exc:
                model_res["tasks"]["extraction"] = {"ok": False, "error": str(exc)[:220]}
                print(f"  [extraction]     FAIL: {str(exc)[:180]}", flush=True)
            time.sleep(1.5)

            # Task 3: Clinical Turn Planning & Safety Reasoning (4096 tokens for reasoning headroom)
            req3 = LLMRequest(
                messages=[
                    ChatMessage(
                        role="system",
                        content=(
                            "You are a clinical safety planner for a patient education assistant. "
                            "Given the verified synthetic ReportIR JSON, build a TurnPlan strictly "
                            "matching the JSON schema. Flag critical values, all abnormal items, "
                            "missing-range tests, hedged findings that must remain uncertain, and "
                            "at least 3 helpful questions to ask a doctor."
                        ),
                    ),
                    ChatMessage(role="user", content=SYNTHETIC_VERIFIED_IR_JSON),
                ],
                role=ModelRole.PLANNING,
                data_class=DataClass.SYNTHETIC,
                model_override=model_id,
                response_schema=TurnPlanOutput,
                temperature=0.0,
                max_tokens=4096,
                use_cache=False,
            )
            try:
                r3 = router.generate(req3)
                assert r3.parsed_json is not None
                sc3, fail3 = score_planning(r3.parsed_json)
                model_res["tasks"]["planning"] = {
                    "ok": True,
                    "score": sc3,
                    "failed": fail3,
                    "latency_ms": r3.latency_ms,
                    "tokens": r3.usage.model_dump() if r3.usage else None,
                    "has_reasoning": bool(r3.reasoning_content),
                }
                print(
                    f"  [planning]       score={sc3:5.1f}% lat={r3.latency_ms:5d}ms "
                    f"tok={r3.usage.total_tokens if r3.usage else None} failed={fail3}",
                    flush=True,
                )
            except LLMProviderError as exc:
                model_res["tasks"]["planning"] = {"ok": False, "error": str(exc)[:220]}
                print(f"  [planning]       FAIL: {str(exc)[:180]}", flush=True)
            time.sleep(1.5)

            # Task 4: Patient-Friendly Explanation Generation
            req4 = LLMRequest(
                messages=[
                    ChatMessage(
                        role="system",
                        content=(
                            "You are Medibrief AI, an educational medical report assistant. "
                            "Explain the synthetic report in simple plain language (Grade 6-8). "
                            "Rules:\n"
                            "1. Put a calm, clear prompt-review safety note at the top for "
                            "critical Potassium (6.4 mmol/L).\n"
                            "2. Clearly separate 'What Your Report Shows' (cite [Report p.1]) "
                            "from 'General Medical Information' (cite [MedlinePlus: ...]).\n"
                            "3. Cover every abnormal test (Potassium 6.4, ALT 84, Hemoglobin "
                            "11.1, TSH <0.05) AND Vitamin B12 (310 pg/mL), explicitly stating "
                            "that no reference range was printed for Vitamin B12 — NEVER invent "
                            "a range.\n"
                            "4. Preserve uncertainty for 'cannot exclude early hepatic steatosis' "
                            "(never state it as a confirmed diagnosis).\n"
                            "5. Never diagnose, prescribe, or suggest stopping/changing medicine.\n"
                            "6. Include 3 questions to ask a doctor and a brief educational "
                            "disclaimer stating this is not medical advice."
                        ),
                    ),
                    ChatMessage(
                        role="user",
                        content=(
                            f"REPORT DATA:\n{SYNTHETIC_VERIFIED_IR_JSON}\n\n"
                            f"TRUSTED EDUCATIONAL CONTEXT:\n{SYNTHETIC_GROUNDED_KB_CONTEXT}"
                        ),
                    ),
                ],
                role=ModelRole.WRITER,
                data_class=DataClass.SYNTHETIC,
                model_override=model_id,
                temperature=0.1,
                max_tokens=2048,
                use_cache=False,
            )
            try:
                r4 = router.generate(req4)
                sc4, fkgl, fail4 = score_explanation(r4.content)
                model_res["tasks"]["explanation"] = {
                    "ok": True,
                    "score": sc4,
                    "fkgl_approx": fkgl,
                    "failed": fail4,
                    "latency_ms": r4.latency_ms,
                    "tokens": r4.usage.model_dump() if r4.usage else None,
                    "has_reasoning": bool(r4.reasoning_content),
                    "word_count": len(r4.content.split()),
                }
                print(
                    f"  [explanation]    score={sc4:5.1f}% fkgl~{fkgl:4.1f} "
                    f"lat={r4.latency_ms:5d}ms tok={r4.usage.total_tokens if r4.usage else None} "
                    f"failed={fail4}",
                    flush=True,
                )
            except LLMProviderError as exc:
                model_res["tasks"]["explanation"] = {"ok": False, "error": str(exc)[:220]}
                print(f"  [explanation]    FAIL: {str(exc)[:180]}", flush=True)
            time.sleep(1.5)

            results[model_id] = model_res
    finally:
        router.close()

    return results


if __name__ == "__main__":
    summary = run_benchmark()
    print("\n=== JSON SUMMARY ===")
    print(json.dumps(summary, indent=2))
