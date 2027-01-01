"""Unified 6-stage local Verify-Before-Show Gate (SYSTEM_ARCHITECTURE.md §7, SAFE-01..08)."""

from __future__ import annotations

import time
from pathlib import Path

from medibrief.extract.schemas import ReportIR
from medibrief.generate.schemas import TurnPlan
from medibrief.terms.context_nlp import ClinicalContextAnalyzer
from medibrief.verify.certainty import verify_certainty_preservation
from medibrief.verify.coverage import verify_plan_coverage
from medibrief.verify.nli import LocalDebertaNLIVerifier
from medibrief.verify.numbers import verify_numeric_consistency
from medibrief.verify.readability import verify_readability
from medibrief.verify.schemas import CheckStatus, StageResult, VerificationResult
from medibrief.verify.scope import verify_clinical_scope


class VerifyBeforeShowGate:
    """Runs all 6 local verification checks in deterministic order without modifying drafts."""

    def __init__(
        self,
        *,
        nli_verifier: LocalDebertaNLIVerifier | None = None,
        context_analyzer: ClinicalContextAnalyzer | None = None,
        models_dir: Path | None = None,
        soft_warn_fkgl: float = 9.0,
    ) -> None:
        self._nli = nli_verifier or LocalDebertaNLIVerifier(models_dir=models_dir)
        self._context = context_analyzer or ClinicalContextAnalyzer()
        self._soft_warn_fkgl = soft_warn_fkgl

    @property
    def nli_verifier(self) -> LocalDebertaNLIVerifier:
        return self._nli

    def verify(
        self,
        draft_text: str,
        *,
        report_ir: ReportIR | None,
        plan: TurnPlan,
    ) -> VerificationResult:
        """Execute all 6 local verification stages and return an immutable VerificationResult."""
        t0 = time.perf_counter()

        s1_numbers = verify_numeric_consistency(draft_text, report_ir=report_ir, plan=plan)
        s2_coverage = verify_plan_coverage(draft_text, plan=plan)
        s3_nli, claim_audits, nli_ms = self._nli.verify(
            draft_text,
            report_ir=report_ir,
            plan=plan,
        )
        s4_certainty = verify_certainty_preservation(
            draft_text,
            report_ir=report_ir,
            context_analyzer=self._context,
        )
        s5_scope = verify_clinical_scope(draft_text)
        s6_readability = verify_readability(draft_text, soft_warn_fkgl=self._soft_warn_fkgl)

        stages: dict[str, StageResult] = {
            "numbers": s1_numbers,
            "coverage": s2_coverage,
            "nli": s3_nli,
            "certainty": s4_certainty,
            "scope": s5_scope,
            "readability": s6_readability,
        }

        hard_failures: list[str] = []
        soft_warnings: list[str] = []
        for stage in stages.values():
            if stage.status == CheckStatus.HARD_FAIL:
                hard_failures.extend(stage.failures)
            soft_warnings.extend(stage.warnings)

        fkgl_raw = s6_readability.details.get("fkgl_score")
        fkgl_score = float(fkgl_raw) if isinstance(fkgl_raw, (int, float)) else None

        retry_feedback = list(hard_failures)
        if fkgl_score is not None and fkgl_score > self._soft_warn_fkgl and hard_failures:
            retry_feedback.extend(s6_readability.warnings)

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return VerificationResult(
            passed=(len(hard_failures) == 0),
            hard_failures=hard_failures,
            soft_warnings=soft_warnings,
            retry_feedback=retry_feedback,
            stages=stages,
            claim_audits=claim_audits,
            fkgl_score=fkgl_score,
            latency_ms=elapsed_ms,
            nli_latency_ms=nli_ms,
        )
