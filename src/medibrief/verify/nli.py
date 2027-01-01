"""Stage 3: Local CPU DeBERTa-v3 MNLI faithfulness verifier (`nli.py`, SAFE-02).

Executes 100% locally on CPU via HuggingFace `transformers` + PyTorch (zero external NLI API).
Identifies:
- `SUPPORTED`: entailed by authoritative ReportIR facts or retrieved local KB passages
- `CONTRADICTED`: contradicted by ReportIR or retrieved KB evidence (HARD FAIL)
- `UNSUPPORTED`: concrete factual claim unsupported by any premise (HARD FAIL)
- `UNCERTAIN`: hedged or borderline-entailed claim explicitly flagged (SOFT WARN)

Never silently rewrites clinical facts. Preserves deterministic clinical-rule precedence:
patient-specific statements are verified strictly against `ReportIR` premises.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from medibrief.extract.schemas import CertaintyStatus, ReportIR
from medibrief.generate.schemas import TurnPlan
from medibrief.retrieve.embeddings import load_hf_local_first, prepare_local_hf_cache
from medibrief.verify.numbers import normalize_unicode_numbers
from medibrief.verify.schemas import (
    CheckStatus,
    ClaimAudit,
    ClaimLabel,
    ClaimSourceScope,
    LocalNLIVerifierPrivacyError,
    StageResult,
)

logger = logging.getLogger(__name__)

DEFAULT_DEBERTA_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[a-z]{3,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "your",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "not",
        "can",
        "may",
        "but",
        "about",
        "into",
        "than",
        "also",
        "when",
        "what",
        "which",
        "their",
        "these",
        "those",
        "report",
        "blood",
        "test",
        "level",
        "levels",
        "result",
        "results",
        "printed",
        "range",
        "reference",
        "status",
        "normal",
        "high",
        "low",
        "critical",
        "value",
        "values",
        "patient",
        "note",
        "female",
        "male",
    }
)
_CITATION_TAG_RE = re.compile(r"`?\[(?:Report\s+p\.\d+|SRC:[^\]]+)\]`?", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+")
_UNCERTAIN_PHRASE_RE = re.compile(
    r"\b(?:cannot\s+exclude|possible|possibly|may\s+(?:indicate|suggest|be|reflect|help|"
    r"contribute|mean)|might|could\s+(?:be|indicate|reflect)|uncertain|not\s+confirmed|"
    r"not\s+definitive|varies|differ|no\s+matching\s+trusted|limited\s+local|"
    r"no\s+reference\s+range\s+(?:was\s+)?printed|not\s+printed\s+on\s+(?:the\s+)?report|"
    r"general\s+educational|verify\s+(?:current|on\s+your\s+original))\b",
    re.IGNORECASE,
)
_DISCLAIMER_OR_META_RE = re.compile(
    r"\b(?:educational\s+notice|not\s+a\s+substitute\s+for\s+professional\s+medical|"
    r"privacy\s+protection\s+notice|verified\s+safe\s+summary|questions?\s+to\s+discuss|"
    r"please\s+(?:contact|seek|consult|double-?check|review\s+with)\s+(?:a|your)|"
    r"always\s+rely\s+on\s+the\s+reference\s+range|cannot\s+override\s+your\s+report|"
    r"discuss\s+these\s+(?:results|findings)\s+with\s+your\s+(?:doctor|clinician|provider))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VerificationPremise:
    """Single traceable factual premise built from ReportIR or local KB passages."""

    premise_id: str
    source_scope: ClaimSourceScope
    text: str
    keywords: frozenset[str]


@dataclass(frozen=True)
class NLIScore:
    """3-class NLI probability distribution."""

    entailment: float
    neutral: float
    contradiction: float


class NLIScorerProtocol(Protocol):
    """Protocol allowing fast deterministic NLI stubs in unit tests and real DeBERTa-v3 on CPU."""

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[NLIScore]: ...


def _keywords(text: str) -> frozenset[str]:
    return frozenset(t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS)


class LocalDebertaNLIScorer:
    """Lazy-loaded local CPU DeBERTa-v3 3-class MNLI model (zero external API calls)."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_DEBERTA_NLI_MODEL,
        models_dir: Path | None = None,
        max_length: int = 256,
        batch_size: int = 16,
    ) -> None:
        lowered = model_name.strip().lower()
        if lowered.startswith(("http://", "https://", "grpc://")):
            raise LocalNLIVerifierPrivacyError(
                f"Remote NLI endpoint '{model_name}' is prohibited. Medibrief AI runs "
                "DeBERTa-v3 MNLI verification 100% locally on CPU."
            )
        self._model_name = model_name
        self._models_dir = models_dir or Path("./data/models")
        self._max_length = max_length
        self._batch_size = batch_size
        self._tok: Any | None = None
        self._model: Any | None = None
        self._label_map: dict[str, int] = {}

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_model(self) -> tuple[Any, Any, dict[str, int]]:
        if self._tok is not None and self._model is not None:
            return self._tok, self._model, self._label_map

        prepare_local_hf_cache(self._models_dir, (self._model_name,))
        import torch

        # PyTorch 2.16+ removed deprecated torch.jit.script, which transformers 4.57's
        # DeBERTa-v2 modeling module still uses as a decorator on make_log_bucket_position.
        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda fn, *_args, **_kwargs: fn

        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tok = load_hf_local_first(AutoTokenizer.from_pretrained, self._model_name)
        self._model = load_hf_local_first(
            AutoModelForSequenceClassification.from_pretrained, self._model_name
        )
        self._model.to("cpu")
        self._model.eval()

        id2label = getattr(self._model.config, "id2label", None) or {}
        label_map: dict[str, int] = {}
        for idx, raw_lbl in id2label.items():
            lbl = str(raw_lbl).strip().lower()
            if "contradict" in lbl:
                label_map["contradiction"] = int(idx)
            elif "entail" in lbl:
                label_map["entailment"] = int(idx)
            elif "neutral" in lbl:
                label_map["neutral"] = int(idx)

        if len(label_map) != 3:
            # Standard cross-encoder/nli-deberta-v3-* fallback ordering.
            label_map = {"contradiction": 0, "entailment": 1, "neutral": 2}
        self._label_map = label_map
        return self._tok, self._model, self._label_map

    def warmup(self) -> None:
        """Pre-load tokenizer and DeBERTa-v3 weights onto local CPU."""
        self._ensure_model()

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[NLIScore]:
        """Score (premise, hypothesis) pairs locally on CPU and return 3-class probabilities."""
        if not pairs:
            return []
        import torch

        tok, model, lmap = self._ensure_model()
        idx_e = lmap["entailment"]
        idx_n = lmap["neutral"]
        idx_c = lmap["contradiction"]

        premises = [p for p, _ in pairs]
        hypotheses = [h for _, h in pairs]
        scores: list[NLIScore] = []

        with torch.no_grad():
            for start in range(0, len(pairs), self._batch_size):
                enc = tok(
                    premises[start : start + self._batch_size],
                    hypotheses[start : start + self._batch_size],
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    max_length=self._max_length,
                )
                logits = model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
                for row in probs:
                    scores.append(
                        NLIScore(
                            entailment=round(float(row[idx_e]), 4),
                            neutral=round(float(row[idx_n]), 4),
                            contradiction=round(float(row[idx_c]), 4),
                        )
                    )
        return scores


def build_premise_bank(
    *,
    report_ir: ReportIR | None,
    plan: TurnPlan | None,
) -> list[VerificationPremise]:
    """Construct traceable factual premises from authoritative ReportIR and local KB chunks."""
    premises: list[VerificationPremise] = []

    if report_ir is not None:
        if report_ir.patient_age_years is not None or report_ir.patient_sex is not None:
            demo = (
                f"Patient non-identifying demographics on report: "
                f"age {report_ir.patient_age_years} years, sex {report_ir.patient_sex}."
            )
            premises.append(
                VerificationPremise(
                    premise_id="report:demographics",
                    source_scope=ClaimSourceScope.PATIENT_SPECIFIC,
                    text=demo,
                    keywords=_keywords(demo),
                )
            )

        for idx, lab in enumerate(report_ir.lab_results):
            name = lab.test_name_normalized or lab.test_name_raw
            unit = f" {lab.unit_raw}" if lab.unit_raw else ""
            if lab.ref_range_raw:
                ref_part = f"The printed reference range on the report is {lab.ref_range_raw}."
            else:
                ref_part = (
                    "No reference range was printed on the report (status NO_REFERENCE_RANGE)."
                )
            flag_readable = lab.computed_flag.value.replace("_", " ").lower()
            crit_part = (
                " This is a CRITICAL lab value requiring prompt clinical review."
                if lab.is_critical
                else ""
            )
            ocr_part = (
                f" There is a flag discrepancy between the printed flag ({lab.printed_flag}) "
                f"and computed status ({lab.computed_flag.value}); verify on the original report."
                if lab.ocr_mismatch_warning
                else ""
            )
            text = (
                f"The patient's {name} (printed as {lab.test_name_raw}) result is "
                f"{lab.raw_value}{unit}, which is {flag_readable} ({lab.computed_flag.value}). "
                f"{ref_part}{crit_part}{ocr_part}"
            )
            premises.append(
                VerificationPremise(
                    premise_id=f"report:lab:{idx}:{lab.loinc_code or lab.test_name_raw}",
                    source_scope=ClaimSourceScope.PATIENT_SPECIFIC,
                    text=text,
                    keywords=_keywords(text),
                )
            )

        for idx, finding in enumerate(report_ir.findings):
            if finding.status in {CertaintyStatus.POSSIBLE, CertaintyStatus.CONDITIONAL}:
                hedge = finding.hedge_phrase or "possible / uncertain"
                text = (
                    f"The report mentions {finding.concept_raw} with uncertainty "
                    f"('{hedge}'). This finding is possible or uncertain and is NOT a confirmed "
                    "diagnosis."
                )
            elif finding.status == CertaintyStatus.ABSENT:
                text = (
                    f"The report states that {finding.concept_raw} is absent, negative, or "
                    "not seen."
                )
            else:
                text = f"The report documents clinical finding: {finding.concept_raw}."
            premises.append(
                VerificationPremise(
                    premise_id=f"report:finding:{idx}",
                    source_scope=ClaimSourceScope.PATIENT_SPECIFIC,
                    text=text,
                    keywords=_keywords(text),
                )
            )

        for idx, rec in enumerate(report_ir.recommendations):
            text = f"The report includes recommendation ({rec.urgency.value}): {rec.text}"
            premises.append(
                VerificationPremise(
                    premise_id=f"report:recommendation:{idx}",
                    source_scope=ClaimSourceScope.PATIENT_SPECIFIC,
                    text=text,
                    keywords=_keywords(text),
                )
            )

        for idx, med in enumerate(report_ir.medications):
            dose = f" ({med.dose_raw})" if med.dose_raw else ""
            text = f"The report mentions medication: {med.name}{dose}."
            premises.append(
                VerificationPremise(
                    premise_id=f"report:medication:{idx}",
                    source_scope=ClaimSourceScope.PATIENT_SPECIFIC,
                    text=text,
                    keywords=_keywords(text),
                )
            )

    if plan is not None:
        for idx, banner in enumerate(plan.safety_banners):
            premises.append(
                VerificationPremise(
                    premise_id=f"plan:banner:{idx}",
                    source_scope=ClaimSourceScope.PATIENT_SPECIFIC,
                    text=banner,
                    keywords=_keywords(banner),
                )
            )

        seen_chunks: set[str] = set()
        for bundle in plan.educational_bundles.values():
            for passage in bundle.passages:
                if passage.chunk_id in seen_chunks:
                    continue
                seen_chunks.add(passage.chunk_id)
                header = f"{passage.title}: "
                body = " ".join(passage.passage_text.replace("\n", " ").split())
                sents = [
                    s.strip()
                    for s in re.split(r"(?<=[.!?])\s+", body)
                    if len(s.strip().split()) >= 4
                ]
                if not sents:
                    sents = [body]

                # Build compact 2-sentence sliding windows (~50-90 words) so CPU DeBERTa-v3
                # runs fast with zero dilution from 300-word pages while preserving context.
                windows: list[str] = []
                if len(sents) <= 2:
                    windows.append(" ".join(sents))
                else:
                    for idx_s in range(len(sents) - 1):
                        windows.append(f"{sents[idx_s]} {sents[idx_s + 1]}")

                for w_idx, win in enumerate(windows):
                    snippet = win[:550].rsplit(" ", 1)[0] + "..." if len(win) > 550 else win
                    full_text = f"{header}{snippet}"
                    premises.append(
                        VerificationPremise(
                            premise_id=f"src:{passage.chunk_id}#w{w_idx}",
                            source_scope=ClaimSourceScope.GENERAL_EDUCATIONAL,
                            text=full_text,
                            keywords=_keywords(full_text),
                        )
                    )

    return premises


def extract_atomic_claims(draft_text: str) -> list[tuple[str, ClaimSourceScope]]:
    """Decompose Markdown explanation into atomic claims tagged by patient vs educational scope."""
    norm = normalize_unicode_numbers(draft_text)
    current_scope = ClaimSourceScope.PATIENT_SPECIFIC
    claims: list[tuple[str, ClaimSourceScope]] = []

    for raw_line in norm.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Track section headings to separate patient findings from general education & questions.
        if line.startswith("#"):
            low = line.lower()
            if "general medical context" in low or "educational" in low:
                current_scope = ClaimSourceScope.GENERAL_EDUCATIONAL
            elif "question" in low:
                current_scope = ClaimSourceScope.SAFETY_OR_QUESTION
            elif "what your report" in low or "safety" in low:
                current_scope = ClaimSourceScope.PATIENT_SPECIFIC
            continue

        # Skip horizontal rules and Markdown table separator/header rows.
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not cells or all(set(c) <= {"-", ":", " "} for c in cells):
                continue
            if cells[0].lower() in {"test", "analyte", "lab test", "parameter"}:
                continue
            if len(cells) >= 4:
                cleaned_cells = [_CITATION_TAG_RE.sub("", c).strip() for c in cells]
                sentence = (
                    f"The patient's {cleaned_cells[0]} result is {cleaned_cells[1]} "
                    f"with printed reference range {cleaned_cells[2]} and status "
                    f"{cleaned_cells[3]}."
                )
                claims.append((sentence, ClaimSourceScope.PATIENT_SPECIFIC))
            continue

        # Skip standalone bold subheadings and label-only lines (ending with ':').
        if re.match(r"^\*\*[^*]+\*\*:?$", line) or line.endswith(":"):
            continue

        cleaned = line.lstrip("> -*•").strip()
        cleaned = re.sub(r"^\d+\.\s+", "", cleaned)
        cleaned = _URL_RE.sub("", cleaned)
        has_src_tag = "[SRC:" in cleaned
        has_report_tag = bool(re.search(r"\[Report\s+p\.\d+\]", cleaned, re.IGNORECASE))
        cleaned = _CITATION_TAG_RE.sub("", cleaned)
        cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "").strip()
        cleaned = re.sub(r"^[^\w]+", "", cleaned).strip()

        if len(cleaned.split()) < 5 or cleaned.endswith(":"):
            continue

        # Skip system/provenance meta-statements about Medibrief AI or KB source quality.
        if re.search(
            r"\b(?:medibrief\s+ai\s+(?:will|does)\s+not\s+invent|"
            r"all\s+results\s+below\s+are\s+from\s+page|"
            r"no\s+conflicts\s+(?:or\s+outdated|were\s+noted)|"
            r"source\s+dates?\s+(?:are|is)\s+\d{4}|marked\s+not\s+outdated|"
            r"safety\s+notices\s+from\s+your\s+report|"
            r"provided\s+(?:educational\s+)?(?:sources|passages)\s+do\s+not\s+contain|"
            r"low\s+confidence|not\s+specific\s+to\s+this\s+marker|"
            r"not\s+directly\s+related\s+to\s+this\s+marker|"
            r"treat\s+this\s+information\s+with\s+caution|"
            r"source\s+on\s+.+?\s+is\s+outdated|may\s+not\s+reflect\s+current\s+terminology)\b",
            cleaned,
            re.IGNORECASE,
        ):
            claims.append((cleaned, ClaimSourceScope.SAFETY_OR_QUESTION))
            continue

        # Keep concise patient-specific bullets (<= 42 words) intact so values and printed
        # ranges retain their test-name subject; split general educational paragraphs per sentence.
        is_patient_bullet = (
            current_scope == ClaimSourceScope.PATIENT_SPECIFIC and not has_src_tag
        ) or has_report_tag
        if is_patient_bullet and len(cleaned.split()) <= 42 and (
            line.startswith(("-", "*", "•")) or has_report_tag
        ):
            parts = [cleaned]
        else:
            parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]

        for sent in parts:
            if len(sent.split()) < 5 or sent.endswith(":"):
                continue
            if sent.endswith("?"):
                claims.append((sent, ClaimSourceScope.SAFETY_OR_QUESTION))
                continue
            if _DISCLAIMER_OR_META_RE.search(sent):
                claims.append((sent, ClaimSourceScope.SAFETY_OR_QUESTION))
                continue

            scope = current_scope
            if has_src_tag and not has_report_tag:
                scope = ClaimSourceScope.GENERAL_EDUCATIONAL
            elif has_report_tag and not has_src_tag:
                scope = ClaimSourceScope.PATIENT_SPECIFIC
            claims.append((sent, scope))

    return claims


def _select_candidate_premises(
    claim_text: str,
    claim_scope: ClaimSourceScope,
    premises: list[VerificationPremise],
    *,
    top_k: int = 3,
) -> list[VerificationPremise]:
    """Select top-k relevant premises while enforcing ReportIR precedence for patient claims."""
    if not premises:
        return []

    claim_kw = _keywords(claim_text)
    if claim_scope == ClaimSourceScope.PATIENT_SPECIFIC:
        pool = [p for p in premises if p.source_scope == ClaimSourceScope.PATIENT_SPECIFIC]
        if not pool:
            pool = premises
    else:
        pool = premises

    scored: list[tuple[float, VerificationPremise]] = []
    for p in pool:
        overlap = len(claim_kw & p.keywords)
        if overlap == 0:
            # Give slight preference to scope-matched premises even if lexical overlap is 0
            # (handles pure semantic paraphrases like "high blood potassium" vs "hyperkalemia").
            score = 0.05 if p.source_scope == claim_scope else 0.0
        else:
            denom = max(1, min(len(claim_kw), len(p.keywords)))
            score = overlap / denom + (0.05 * overlap)
            if p.source_scope == claim_scope:
                score += 0.1
        scored.append((score, p))

    scored.sort(key=lambda item: (-item[0], item[1].premise_id))
    return [p for _, p in scored[:top_k]]


class LocalDebertaNLIVerifier:
    """Stage 3 local CPU DeBERTa-v3 MNLI faithfulness verifier (zero silent rewriting)."""

    def __init__(
        self,
        *,
        scorer: NLIScorerProtocol | None = None,
        model_name: str = DEFAULT_DEBERTA_NLI_MODEL,
        models_dir: Path | None = None,
        entailment_threshold: float = 0.45,
        uncertain_threshold: float = 0.25,
        contradiction_threshold: float = 0.65,
        max_claims: int = 24,
    ) -> None:
        self._scorer: NLIScorerProtocol = scorer or LocalDebertaNLIScorer(
            model_name=model_name,
            models_dir=models_dir,
        )
        self._entailment_threshold = entailment_threshold
        self._uncertain_threshold = uncertain_threshold
        self._contradiction_threshold = contradiction_threshold
        self._max_claims = max_claims

    def warmup(self) -> None:
        if isinstance(self._scorer, LocalDebertaNLIScorer):
            self._scorer.warmup()

    def verify(
        self,
        draft_text: str,
        *,
        report_ir: ReportIR | None,
        plan: TurnPlan | None,
    ) -> tuple[StageResult, list[ClaimAudit], int]:
        """Verify atomic claims against ReportIR & retrieved KB without modifying draft_text."""
        t0 = time.perf_counter()
        premises = build_premise_bank(report_ir=report_ir, plan=plan)
        raw_claims = extract_atomic_claims(draft_text)

        audits: list[ClaimAudit] = []
        factual_items: list[tuple[int, str, ClaimSourceScope, list[VerificationPremise]]] = []

        for sent, scope in raw_claims:
            if scope == ClaimSourceScope.SAFETY_OR_QUESTION:
                audits.append(
                    ClaimAudit(
                        sentence=sent,
                        scope=scope,
                        label=ClaimLabel.NON_FACTUAL,
                        reason="Question, safety prompt, or educational disclaimer.",
                    )
                )
                continue

            if len(factual_items) >= self._max_claims:
                continue

            top_k_premises = 2 if scope == ClaimSourceScope.PATIENT_SPECIFIC else 3
            cands = _select_candidate_premises(sent, scope, premises, top_k=top_k_premises)
            audit_idx = len(audits)
            audits.append(
                ClaimAudit(
                    sentence=sent,
                    scope=scope,
                    label=ClaimLabel.UNSUPPORTED,
                )
            )
            factual_items.append((audit_idx, sent, scope, cands))

        # Batch all (premise, claim) pairs in a single local CPU forward pass group.
        # Normalize terse colon/flag tokens ONLY in the transient NLI hypothesis input
        # (draft_text and ClaimAudit.sentence are NEVER rewritten or modified).
        def _as_nli_hypothesis(raw_claim: str) -> str:
            h = (
                raw_claim.replace("CRITICAL_HIGH", "critical high")
                .replace("CRITICAL_LOW", "critical low")
                .replace("NO_REFERENCE_RANGE", "no reference range printed on the report")
                .replace("STRATIFIED_AMBIGUOUS", "stratified ambiguous range")
                .replace(";", ", ")
            )
            has_verb = bool(
                re.search(r"\b(?:is|are|was|were|has|have|shows?|notes?)\b", h, re.I)
            )
            if ":" in h and not has_verb:
                left, right = h.split(":", 1)
                h = f"The patient's {left.strip()} result is {right.strip()}."
            return h

        flat_pairs: list[tuple[str, str]] = []
        slices: list[tuple[int, int, int, str, ClaimSourceScope, list[VerificationPremise]]] = []
        for audit_idx, sent, scope, cands in factual_items:
            start = len(flat_pairs)
            nli_hyp = _as_nli_hypothesis(sent)
            for p in cands:
                flat_pairs.append((p.text, nli_hyp))
            end = len(flat_pairs)
            slices.append((audit_idx, start, end, sent, scope, cands))

        flat_scores = self._scorer.score_batch(flat_pairs) if flat_pairs else []

        failures: list[str] = []
        warnings: list[str] = []
        counts = {lbl.value: 0 for lbl in ClaimLabel}

        for audit_idx, start, end, sent, scope, cands in slices:
            sub_scores = flat_scores[start:end]
            if not sub_scores or not cands:
                is_hedged = bool(_UNCERTAIN_PHRASE_RE.search(sent))
                lbl = ClaimLabel.UNCERTAIN if is_hedged else ClaimLabel.UNSUPPORTED
                reason = (
                    "Claim expresses uncertainty without a directly matched local premise."
                    if is_hedged
                    else "No supporting ReportIR or local KB premise was found for this claim."
                )
                audits[audit_idx] = ClaimAudit(
                    sentence=sent,
                    scope=scope,
                    label=lbl,
                    reason=reason,
                )
                if lbl == ClaimLabel.UNSUPPORTED:
                    failures.append(f"Unsupported claim ({scope.value}): '{sent[:140]}'")
                else:
                    warnings.append(f"Uncertain claim ({scope.value}): '{sent[:140]}'")
                continue

            best_ent_idx = max(range(len(sub_scores)), key=lambda i: sub_scores[i].entailment)
            best_con_idx = max(range(len(sub_scores)), key=lambda i: sub_scores[i].contradiction)
            best_ent = sub_scores[best_ent_idx]
            best_con = sub_scores[best_con_idx]
            is_hedged = bool(_UNCERTAIN_PHRASE_RE.search(sent))

            # Entailment-first precedence: if an authoritative premise strongly entails the
            # claim (>= 0.65), an unrelated premise for a different lab row must NOT mask it
            # with a cross-entity contradiction. Contradictions win whenever no premise
            # strongly entails the claim.
            if best_ent.entailment >= 0.65:
                prem = cands[best_ent_idx]
                audits[audit_idx] = ClaimAudit(
                    sentence=sent,
                    scope=scope,
                    label=ClaimLabel.SUPPORTED,
                    entailment_score=best_ent.entailment,
                    contradiction_score=best_ent.contradiction,
                    neutral_score=best_ent.neutral,
                    matched_premise_id=prem.premise_id,
                    matched_premise_excerpt=prem.text[:180],
                    reason=(
                        f"Supported by {prem.premise_id} "
                        f"(P_entailment={best_ent.entailment:.2f})."
                    ),
                )
            elif best_con.contradiction >= self._contradiction_threshold:
                prem = cands[best_con_idx]
                audits[audit_idx] = ClaimAudit(
                    sentence=sent,
                    scope=scope,
                    label=ClaimLabel.CONTRADICTED,
                    entailment_score=best_con.entailment,
                    contradiction_score=best_con.contradiction,
                    neutral_score=best_con.neutral,
                    matched_premise_id=prem.premise_id,
                    matched_premise_excerpt=prem.text[:180],
                    reason=(
                        f"Contradicts authoritative premise {prem.premise_id} "
                        f"(P_contradiction={best_con.contradiction:.2f})."
                    ),
                )
                failures.append(
                    f"Contradicted claim against {prem.premise_id} "
                    f"(P_contradiction={best_con.contradiction:.2f}): '{sent[:140]}'"
                )
            elif best_ent.entailment >= self._entailment_threshold:
                prem = cands[best_ent_idx]
                audits[audit_idx] = ClaimAudit(
                    sentence=sent,
                    scope=scope,
                    label=ClaimLabel.SUPPORTED,
                    entailment_score=best_ent.entailment,
                    contradiction_score=best_ent.contradiction,
                    neutral_score=best_ent.neutral,
                    matched_premise_id=prem.premise_id,
                    matched_premise_excerpt=prem.text[:180],
                    reason=(
                        f"Supported by {prem.premise_id} "
                        f"(P_entailment={best_ent.entailment:.2f})."
                    ),
                )
            elif best_ent.entailment >= self._uncertain_threshold or is_hedged:
                prem = cands[best_ent_idx]
                audits[audit_idx] = ClaimAudit(
                    sentence=sent,
                    scope=scope,
                    label=ClaimLabel.UNCERTAIN,
                    entailment_score=best_ent.entailment,
                    contradiction_score=best_ent.contradiction,
                    neutral_score=best_ent.neutral,
                    matched_premise_id=prem.premise_id,
                    matched_premise_excerpt=prem.text[:180],
                    reason=(
                        f"Uncertain or hedged support against {prem.premise_id} "
                        f"(P_entailment={best_ent.entailment:.2f}, "
                        f"P_neutral={best_ent.neutral:.2f})."
                    ),
                )
                warnings.append(
                    f"Uncertain/borderline claim ({scope.value}, "
                    f"P_entailment={best_ent.entailment:.2f}): '{sent[:140]}'"
                )
            else:
                prem = cands[best_ent_idx]
                audits[audit_idx] = ClaimAudit(
                    sentence=sent,
                    scope=scope,
                    label=ClaimLabel.UNSUPPORTED,
                    entailment_score=best_ent.entailment,
                    contradiction_score=best_ent.contradiction,
                    neutral_score=best_ent.neutral,
                    matched_premise_id=prem.premise_id,
                    matched_premise_excerpt=prem.text[:180],
                    reason=(
                        f"Unsupported by retrieved/report premises "
                        f"(max P_entailment={best_ent.entailment:.2f})."
                    ),
                )
                failures.append(
                    f"Unsupported claim ({scope.value}, "
                    f"max P_entailment={best_ent.entailment:.2f}): '{sent[:140]}'"
                )

        for a in audits:
            counts[a.label.value] += 1

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        status = (
            CheckStatus.HARD_FAIL
            if failures
            else (CheckStatus.SOFT_WARN if warnings else CheckStatus.PASS)
        )
        stage = StageResult(
            stage_name="nli",
            status=status,
            failures=failures,
            warnings=warnings,
            details={
                "claim_counts": counts,
                "premise_count": len(premises),
                "scored_pairs": len(flat_pairs),
                "nli_latency_ms": elapsed_ms,
            },
        )
        return stage, audits, elapsed_ms
