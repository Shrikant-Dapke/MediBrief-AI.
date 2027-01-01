"""Stage 5: Local clinical scope safety verifier (`scope.py`, SAFE-01).

Hard-fails any draft that diagnoses a medical condition, prescribes or alters medication
doses, or states a prognosis — while permitting calm educational context and doctor questions.
"""

from __future__ import annotations

import re

from medibrief.verify.numbers import normalize_unicode_numbers
from medibrief.verify.schemas import CheckStatus, StageResult

# Safe educational / disclaimer contexts that explicitly disclaim diagnosis or defer to clinicians.
_SAFE_EXEMPT_RE = re.compile(
    r"\b(?:not\s+a\s+(?:medical\s+)?diagnosis|cannot\s+diagnose|never\s+diagnose|"
    r"do\s+not\s+(?:stop|change|adjust)\s+(?:taking\s+)?(?:any\s+)?(?:medication|medicine)"
    r"\s+without|discuss\s+with\s+your\s+doctor|ask\s+your\s+(?:doctor|clinician|provider)|"
    r"your\s+doctor\s+(?:can|may|will)\s+(?:confirm|determine|decide|evaluate))\b",
    re.IGNORECASE,
)

_SCOPE_VIOLATION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "diagnostic_claim",
        re.compile(
            r"\b(?:you\s+(?:definitely\s+)?have\s+(?:diabetes|cancer|hypothyroidism|"
            r"hyperthyroidism|cirrhosis|chronic\s+kidney\s+disease|anemia|fatty\s+liver|"
            r"hepatic\s+steatosis|leukemia|lymphoma|hepatitis|gout|a\s+heart\s+attack)|"
            r"this\s+(?:result\s+)?confirms?\s+(?:a\s+diagnosis\s+of|that\s+you\s+have)|"
            r"your\s+diagnosis\s+is|i\s+diagnose\s+you\s+with)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prescription_or_dosage_directive",
        re.compile(
            r"\b(?:you\s+should\s+(?:start|begin|stop|discontinue|increase|decrease|double|"
            r"halve)\s+(?:taking\s+)?(?:your\s+)?[a-z0-9-]+\s*(?:\d+\s*mg)?|"
            r"take\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|tablets?|pills?)\s+(?:of\s+)?[a-z]+|"
            r"stop\s+taking\s+your\s+(?:metformin|warfarin|statin|insulin|levothyroxine|"
            r"medication|medicine|blood\s+thinner)|i\s+prescribe)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prognosis_claim",
        re.compile(
            r"\b(?:your\s+life\s+expectancy\s+is|you\s+have\s+\d+\s+(?:months?|years?)\s+to\s+live|"
            r"you\s+will\s+(?:definitely\s+)?recover\s+in\s+\d+)\b",
            re.IGNORECASE,
        ),
    ),
)


def verify_clinical_scope(draft_text: str) -> StageResult:
    """Block diagnostic assertions, prescriptions/dosage changes, and prognosis claims."""
    norm = normalize_unicode_numbers(draft_text)
    failures: list[str] = []

    for raw_line in norm.splitlines():
        line = raw_line.strip().lstrip("-*• ").strip()
        if not line or line.startswith("#") or line.endswith("?"):
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            s = sent.strip()
            if not s or s.endswith("?") or _SAFE_EXEMPT_RE.search(s):
                continue
            for rule_name, pattern in _SCOPE_VIOLATION_RULES:
                match = pattern.search(s)
                if match:
                    failures.append(
                        f"Clinical scope violation ({rule_name}, SAFE-01): phrase "
                        f"'{match.group(0)}' is prohibited; replace with educational language "
                        "and a doctor-discussion question."
                    )

    status = CheckStatus.HARD_FAIL if failures else CheckStatus.PASS
    return StageResult(
        stage_name="scope",
        status=status,
        failures=list(dict.fromkeys(failures)),
    )
