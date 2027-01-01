"""Local 6-stage Verify-Before-Show gate (numbers, coverage, NLI, certainty, scope, readability)."""

from medibrief.verify.certainty import verify_certainty_preservation
from medibrief.verify.coverage import verify_plan_coverage
from medibrief.verify.gate import VerifyBeforeShowGate
from medibrief.verify.nli import (
    DEFAULT_DEBERTA_NLI_MODEL,
    LocalDebertaNLIScorer,
    LocalDebertaNLIVerifier,
    NLIScore,
    NLIScorerProtocol,
    build_premise_bank,
    extract_atomic_claims,
)
from medibrief.verify.numbers import normalize_unicode_numbers, verify_numeric_consistency
from medibrief.verify.readability import verify_readability
from medibrief.verify.schemas import (
    CheckStatus,
    ClaimAudit,
    ClaimLabel,
    ClaimSourceScope,
    LocalNLIVerifierPrivacyError,
    StageResult,
    VerificationResult,
)
from medibrief.verify.scope import verify_clinical_scope

__all__ = [
    "CheckStatus",
    "ClaimAudit",
    "ClaimLabel",
    "ClaimSourceScope",
    "DEFAULT_DEBERTA_NLI_MODEL",
    "LocalDebertaNLIScorer",
    "LocalDebertaNLIVerifier",
    "LocalNLIVerifierPrivacyError",
    "NLIScore",
    "NLIScorerProtocol",
    "StageResult",
    "VerificationResult",
    "VerifyBeforeShowGate",
    "build_premise_bank",
    "extract_atomic_claims",
    "normalize_unicode_numbers",
    "verify_certainty_preservation",
    "verify_clinical_scope",
    "verify_numeric_consistency",
    "verify_plan_coverage",
    "verify_readability",
]
