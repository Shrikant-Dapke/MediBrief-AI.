"""Local medspaCy ConText assertion, hedging, and negation detector (SAFE-03).

Preserves clinical uncertainty ("cannot exclude", "possible", "suggestive of", "may represent")
and negation ("no evidence of", "negative for", "ruled out") using medspaCy's ConText
algorithm on local CPU. Never upgrades hedged or negated findings to confirmed diagnoses.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from medibrief.extract.schemas import CertaintyStatus, ClinicalFinding

logger = logging.getLogger(__name__)

# Status precedence when combining LLM extraction with deterministic medspaCy ConText:
# ConText negation/hedging always overrides an overconfident LLM "PRESENT" assertion.
_STATUS_CONSERVATISM: dict[CertaintyStatus, int] = {
    CertaintyStatus.PRESENT: 0,
    CertaintyStatus.PAST: 1,
    CertaintyStatus.CONDITIONAL: 2,
    CertaintyStatus.POSSIBLE: 3,
    CertaintyStatus.ABSENT: 4,
}


class ContextAssertion(BaseModel):
    """ConText assertion output for a single target concept matched in report text."""

    concept: str
    matched_text: str
    status: CertaintyStatus
    is_negated: bool = False
    is_uncertain: bool = False
    is_historical: bool = False
    is_conditional: bool = False
    hedge_phrase: str | None = None
    negation_phrase: str | None = None
    modifiers: list[str] = Field(default_factory=list)


class ClinicalContextAnalyzer:
    """Lazy-loaded local medspaCy ConText analyzer for medical hedging and negation."""

    def __init__(self) -> None:
        self._base_nlp: Any | None = None

    def _ensure_base_nlp(self) -> Any:
        if self._base_nlp is not None:
            return self._base_nlp

        # Silence PyRuSH's verbose loguru DEBUG emission during sentence splitting.
        try:
            from loguru import logger as loguru_logger

            loguru_logger.disable("PyRuSH")
        except Exception as exc:
            logger.debug("Could not disable PyRuSH loguru output: %s", exc)

        import medspacy
        from medspacy.context import ConTextRule

        nlp = medspacy.load(enable=["medspacy_pyrush", "medspacy_context"])
        ctx = nlp.get_pipe("medspacy_context")
        ctx.add(self._build_custom_context_rules(ConTextRule))
        self._base_nlp = nlp
        return self._base_nlp

    @staticmethod
    def _build_custom_context_rules(rule_cls: Any) -> list[Any]:
        """Extend medspaCy's built-in ConText rules with clinical report hedge & clause rules."""
        return [
            # Prevent modifiers from bleeding across semicolon-delimited clinical clauses
            # (e.g., "possible Hashimoto thyroiditis; no evidence of Graves disease").
            rule_cls(";", "TERMINATE", direction="BIDIRECTIONAL"),
            # spaCy splits "cannot" into ["can", "not"], so provide explicit token patterns.
            rule_cls(
                "cannot exclude",
                "POSSIBLE_EXISTENCE",
                pattern=[{"LOWER": "can"}, {"LOWER": "not"}, {"LOWER": "exclude"}],
                direction="FORWARD",
            ),
            rule_cls(
                "cannot rule out",
                "POSSIBLE_EXISTENCE",
                pattern=[{"LOWER": "can"}, {"LOWER": "not"}, {"LOWER": "rule"}, {"LOWER": "out"}],
                direction="FORWARD",
            ),
            rule_cls("unable to exclude", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("unable to rule out", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("may represent", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("might represent", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("could represent", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("suggestive of", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("suspicious for", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("concerning for", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("consistent with", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("differential includes", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("equivocal for", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("indeterminate for", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            rule_cls("borderline", "POSSIBLE_EXISTENCE", direction="FORWARD"),
            # Additional negation phrases common in lab/radiology/pathology reports.
            rule_cls("no evidence of", "NEGATED_EXISTENCE", direction="FORWARD"),
            rule_cls("no definite", "NEGATED_EXISTENCE", direction="FORWARD"),
            rule_cls("negative for", "NEGATED_EXISTENCE", direction="FORWARD"),
            rule_cls("unremarkable for", "NEGATED_EXISTENCE", direction="FORWARD"),
            rule_cls("free of", "NEGATED_EXISTENCE", direction="FORWARD"),
            # Conditional / hypothetical triggers.
            rule_cls("if persistent", "HYPOTHETICAL", direction="BIDIRECTIONAL"),
            rule_cls("if symptomatic", "HYPOTHETICAL", direction="BIDIRECTIONAL"),
            rule_cls("in the setting of", "HYPOTHETICAL", direction="FORWARD"),
            # Historical triggers.
            rule_cls("known case of", "HISTORICAL", direction="FORWARD"),
            rule_cls("status post", "HISTORICAL", direction="FORWARD"),
            rule_cls("s/p", "HISTORICAL", direction="FORWARD"),
        ]

    def analyze_concepts(
        self,
        text: str,
        concepts: list[str],
    ) -> dict[str, ContextAssertion]:
        """Run medspaCy ConText over text for a list of target clinical concept strings."""
        if not text.strip() or not concepts:
            return {}

        from medspacy.ner import TargetMatcher, TargetRule

        nlp = self._ensure_base_nlp()
        # Run PyRuSH sentence segmentation first, then match target spans, then run ConText.
        doc = nlp.make_doc(text)
        doc = nlp.get_pipe("medspacy_pyrush")(doc)

        target_matcher = TargetMatcher(nlp)
        rules: list[Any] = []
        seen_lower: set[str] = set()
        for concept in concepts:
            cleaned = concept.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                rules.append(TargetRule(literal=cleaned, category="FINDING"))
            # Also register adjective-stripped core phrase (e.g., "early hepatic steatosis"
            # -> "hepatic steatosis") if longer than 2 words to improve span matching.
            parts = cleaned.split()
            if len(parts) >= 3 and parts[0].lower() in {
                "early",
                "mild",
                "moderate",
                "severe",
                "benign",
                "possible",
                "suspected",
            }:
                core = " ".join(parts[1:])
                if core.lower() not in seen_lower:
                    seen_lower.add(core.lower())
                    rules.append(TargetRule(literal=core, category="FINDING"))

        if not rules:
            return {}

        target_matcher.add(rules)
        doc = target_matcher(doc)
        doc = nlp.get_pipe("medspacy_context")(doc)

        results_by_lower: dict[str, ContextAssertion] = {}
        for ent in doc.ents:
            assertion = self._assertion_from_entity(doc, ent)
            ent_key = ent.text.strip().lower()
            # Keep the most conservative assertion if a concept appears multiple times.
            existing = results_by_lower.get(ent_key)
            if (
                existing is None
                or _STATUS_CONSERVATISM[assertion.status]
                > _STATUS_CONSERVATISM[existing.status]
            ):
                results_by_lower[ent_key] = assertion

        # Map back to each requested concept (exact match or substring overlap).
        mapped: dict[str, ContextAssertion] = {}
        for concept in concepts:
            ckey = concept.strip().lower()
            if ckey in results_by_lower:
                mapped[concept] = results_by_lower[ckey]
                continue
            for ent_key, assertion in results_by_lower.items():
                if ent_key in ckey or ckey in ent_key:
                    mapped[concept] = assertion.model_copy(update={"concept": concept})
                    break
        return mapped

    @staticmethod
    def _assertion_from_entity(doc: Any, ent: Any) -> ContextAssertion:
        modifiers_raw = list(getattr(ent._, "modifiers", ()) or ())
        modifier_texts: list[str] = []
        hedge_phrase: str | None = None
        negation_phrase: str | None = None

        for mod in modifiers_raw:
            span = getattr(mod, "modifier_span", None)
            if span is not None and len(span) == 2:
                phrase = str(doc[span[0] : span[1]].text).strip()
            else:
                phrase = str(getattr(getattr(mod, "rule", None), "literal", "")).strip()
            category = str(getattr(mod, "category", "")).upper()
            if phrase and phrase not in modifier_texts:
                modifier_texts.append(phrase)
            if category == "POSSIBLE_EXISTENCE" and hedge_phrase is None and phrase:
                hedge_phrase = phrase
            if category == "NEGATED_EXISTENCE" and negation_phrase is None and phrase:
                negation_phrase = phrase

        is_neg = bool(getattr(ent._, "is_negated", False))
        is_unc = bool(getattr(ent._, "is_uncertain", False))
        is_hist = bool(getattr(ent._, "is_historical", False))
        is_hyp = bool(getattr(ent._, "is_hypothetical", False))

        # Precedence: explicit negation > uncertainty/hedging > conditional > historical > present.
        if is_neg:
            status = CertaintyStatus.ABSENT
            hedge_phrase = None
        elif is_unc:
            status = CertaintyStatus.POSSIBLE
            negation_phrase = None
        elif is_hyp:
            status = CertaintyStatus.CONDITIONAL
        elif is_hist:
            status = CertaintyStatus.PAST
        else:
            status = CertaintyStatus.PRESENT

        return ContextAssertion(
            concept=ent.text,
            matched_text=ent.text,
            status=status,
            is_negated=is_neg,
            is_uncertain=is_unc,
            is_historical=is_hist,
            is_conditional=is_hyp,
            hedge_phrase=hedge_phrase,
            negation_phrase=negation_phrase,
            modifiers=modifier_texts,
        )

    def enrich_findings(
        self,
        text: str,
        findings: list[ClinicalFinding],
    ) -> list[ClinicalFinding]:
        """Cross-check and enrich LLM-extracted findings using local medspaCy ConText.

        Safety invariant (SAFE-03):
        - If medspaCy ConText detects negation, uncertainty, conditional, or historical
          context, it overrides an overconfident LLM `PRESENT` status and records the
          verbatim modifier phrase.
        - Conversely, if the LLM already flagged a finding as `POSSIBLE` or `ABSENT` with a
          verbatim hedge phrase present in the text, medspaCy never weakens it to `PRESENT`.
        """
        if not findings:
            return []

        concepts = [f.concept_raw for f in findings]
        assertions = self.analyze_concepts(text, concepts)
        text_lower = text.lower()
        enriched: list[ClinicalFinding] = []

        for finding in findings:
            ctx = assertions.get(finding.concept_raw)
            if ctx is None:
                enriched.append(finding)
                continue

            # Choose the more conservative status (never silently upgrade POSSIBLE -> PRESENT).
            if _STATUS_CONSERVATISM[ctx.status] >= _STATUS_CONSERVATISM[finding.status]:
                final_status = ctx.status
                engine_tag: str = "medspacy_context"
            else:
                final_status = finding.status
                engine_tag = "hybrid"

            hedge = ctx.hedge_phrase or finding.hedge_phrase
            if hedge and hedge.lower() not in text_lower and ctx.hedge_phrase is None:
                # Only retain verbatim hedge phrases grounded in source text.
                hedge = None

            neg_phrase = ctx.negation_phrase or finding.negation_phrase
            merged_mods = list(dict.fromkeys([*ctx.modifiers, *finding.context_modifiers]))

            # Normalize trailing punctuation on modifier phrases.
            if hedge:
                hedge = re.sub(r"[\s.,;:]+$", "", hedge).strip()
            if neg_phrase:
                neg_phrase = re.sub(r"[\s.,;:]+$", "", neg_phrase).strip()

            enriched.append(
                finding.model_copy(
                    update={
                        "status": final_status,
                        "hedge_phrase": hedge,
                        "negation_phrase": neg_phrase,
                        "context_modifiers": merged_mods,
                        "context_engine": engine_tag,
                    }
                )
            )
        return enriched
