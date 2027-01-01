"""Local medical terminology, LOINC alias matching, and medspaCy ConText NLP."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from medibrief.terms.loinc import (
    DEFAULT_LOINC_CATALOG_PATH,
    LoincEntry,
    LoincMatch,
    LoincRegistry,
)

if TYPE_CHECKING:
    from medibrief.terms.context_nlp import ClinicalContextAnalyzer, ContextAssertion

_CONTEXT_EXPORTS = frozenset({"ClinicalContextAnalyzer", "ContextAssertion"})


def __getattr__(name: str) -> Any:
    """Lazy-load ConText NLP exports to avoid circular imports with extract."""
    if name in _CONTEXT_EXPORTS:
        from medibrief.terms import context_nlp

        return getattr(context_nlp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ClinicalContextAnalyzer",
    "ContextAssertion",
    "DEFAULT_LOINC_CATALOG_PATH",
    "LoincEntry",
    "LoincMatch",
    "LoincRegistry",
]
