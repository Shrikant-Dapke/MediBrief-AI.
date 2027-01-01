"""Stage 6: Local patient readability verifier (`readability.py`, soft advisory check).

Computes Flesch-Kincaid Grade Level (FKGL) and SMOG via local `textstat` on prose text
(excluding Markdown tables, URLs, and citation codes so metadata does not skew syllable
counts). Soft-warns when FKGL > 9.0 (target mean <= 8.0, QG-4).
"""

from __future__ import annotations

import re

import textstat

from medibrief.verify.numbers import normalize_unicode_numbers
from medibrief.verify.schemas import CheckStatus, StageResult

_URL_RE = re.compile(r"https?://\S+")
_CITATION_RE = re.compile(r"`?\[(?:Report\s+p\.\d+|SRC:[^\]]+)\]`?", re.IGNORECASE)
_MD_SYNTAX_RE = re.compile(r"[*_`#>]+")


def _extract_prose_for_readability(markdown_text: str) -> str:
    prose_lines: list[str] = []
    for raw_line in normalize_unicode_numbers(markdown_text).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("|") or line.startswith("#"):
            continue
        cleaned = _URL_RE.sub("", line)
        cleaned = _CITATION_RE.sub("", cleaned)
        cleaned = _MD_SYNTAX_RE.sub("", cleaned)
        cleaned = cleaned.lstrip("-• ").strip()
        if len(cleaned.split()) >= 4:
            prose_lines.append(cleaned)
    return " ".join(prose_lines)


def verify_readability(
    draft_text: str,
    *,
    soft_warn_fkgl: float = 9.0,
) -> StageResult:
    """Measure local FKGL/SMOG readability (soft advisory warning only; never hard-fails)."""
    prose = _extract_prose_for_readability(draft_text)
    word_count = len(prose.split())
    if word_count < 15:
        return StageResult(
            stage_name="readability",
            status=CheckStatus.PASS,
            details={"fkgl_score": None, "smog_score": None, "word_count": word_count},
        )

    fkgl = round(float(textstat.flesch_kincaid_grade(prose)), 2)
    smog = round(float(textstat.smog_index(prose)), 2)

    warnings: list[str] = []
    status = CheckStatus.PASS
    if fkgl > soft_warn_fkgl:
        status = CheckStatus.SOFT_WARN
        warnings.append(
            f"Readability advisory: FKGL={fkgl:.2f} exceeds {soft_warn_fkgl:.1f} "
            "(target mean <= 8.0); consider shorter sentences and simpler plain-language phrasing."
        )

    return StageResult(
        stage_name="readability",
        status=status,
        warnings=warnings,
        details={"fkgl_score": fkgl, "smog_score": smog, "word_count": word_count},
    )
