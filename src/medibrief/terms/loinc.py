"""Local LOINC and US/Indian laboratory alias resolver using exact lookup + rapidfuzz."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process

from medibrief.extract.schemas import LabResult

DEFAULT_LOINC_CATALOG_PATH = Path(__file__).resolve().parent / "loinc_catalog.yaml"

_NON_ALNUM_RE = re.compile(r"[^a-z0-9+]+")
_PAREN_RE = re.compile(r"\(([^)]+)\)")
_SPECIMEN_PREFIX_RE = re.compile(
    r"^(?:serum|sr\.?|s\.?|plasma|blood|whole\s+blood|total)\s+",
    re.IGNORECASE,
)


def _normalize_key(raw: str) -> str:
    cleaned = raw.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2013", "-").lower()
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned).strip()
    return " ".join(cleaned.split())


class LoincEntry(BaseModel):
    """Single canonical LOINC analyte entry with US & Indian aliases."""

    loinc: str
    canonical_name: str
    analyte_key: str
    panel: str = "General"
    aliases: list[str] = Field(default_factory=list)


class LoincMatch(BaseModel):
    """Result of resolving a raw lab test name against the local LOINC catalog."""

    loinc_code: str
    canonical_name: str
    analyte_key: str
    panel: str
    confidence: float = Field(ge=0.0, le=1.0)
    matched_via: str


class LoincRegistry:
    """Deterministic + rapidfuzz local LOINC & Indian/US lab alias matcher."""

    def __init__(
        self,
        *,
        catalog_path: Path = DEFAULT_LOINC_CATALOG_PATH,
        extra_loinc_csv: Path | None = None,
        fuzzy_cutoff: float = 86.0,
    ) -> None:
        self._fuzzy_cutoff = fuzzy_cutoff
        self._entries: list[LoincEntry] = []
        self._by_loinc: dict[str, LoincEntry] = {}
        self._alias_index: dict[str, LoincEntry] = {}

        self._load_yaml(catalog_path)
        if extra_loinc_csv is not None and extra_loinc_csv.exists():
            self._load_loinc_csv(extra_loinc_csv)

        self._alias_keys: list[str] = list(self._alias_index.keys())
        self._alias_keys_longest_first: list[str] = sorted(
            self._alias_keys,
            key=lambda k: (-len(k.split()), -len(k), k),
        )

    def _register_entry(self, entry: LoincEntry) -> None:
        self._entries.append(entry)
        self._by_loinc[entry.loinc] = entry
        for candidate in [entry.canonical_name, *entry.aliases]:
            norm = _normalize_key(candidate)
            if norm and norm not in self._alias_index:
                self._alias_index[norm] = entry

    def _load_yaml(self, path: Path) -> None:
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for item in raw.get("entries") or []:
            self._register_entry(LoincEntry.model_validate(item))

    def _load_loinc_csv(self, csv_path: Path) -> None:
        """Optionally ingest a user-supplied Regenstrief LoincTableCore.csv locally."""
        with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                code = (row.get("LOINC_NUM") or "").strip()
                name = (row.get("LONG_COMMON_NAME") or row.get("SHORTNAME") or "").strip()
                short = (row.get("SHORTNAME") or "").strip()
                component = (row.get("COMPONENT") or "").strip()
                if not code or not name or code in self._by_loinc:
                    continue
                aliases = [x for x in (short, component) if x and x != name]
                self._register_entry(
                    LoincEntry(
                        loinc=code,
                        canonical_name=name,
                        analyte_key=_normalize_key(component or short or name).replace(" ", "_"),
                        panel=(row.get("CLASS") or "LOINC").strip(),
                        aliases=aliases,
                    )
                )

    def lookup_by_loinc(self, loinc_code: str) -> LoincEntry | None:
        """Look up a registered analyte entry by exact LOINC code."""
        return self._by_loinc.get(loinc_code.strip())

    def resolve(self, raw_test_name: str) -> LoincMatch | None:
        """Resolve a US or Indian lab test label to a canonical LOINC code."""
        if not raw_test_name or not raw_test_name.strip():
            return None

        # Stage 1: Exact normalized match.
        norm = _normalize_key(raw_test_name)
        if norm in self._alias_index:
            entry = self._alias_index[norm]
            return LoincMatch(
                loinc_code=entry.loinc,
                canonical_name=entry.canonical_name,
                analyte_key=entry.analyte_key,
                panel=entry.panel,
                confidence=1.0,
                matched_via="exact_alias",
            )

        # Stage 2: Parenthetical token or specimen-prefix stripped exact match
        # (e.g., "SGPT (ALT) - Serum" -> "sgpt" or "alt"; "Sr. Creatinine" -> "creatinine").
        candidates: list[str] = []
        stripped_prefix = _SPECIMEN_PREFIX_RE.sub("", raw_test_name.strip()).strip()
        if stripped_prefix and stripped_prefix != raw_test_name.strip():
            candidates.append(stripped_prefix)
        for inner in _PAREN_RE.findall(raw_test_name):
            candidates.append(inner.strip())
        without_parens = _PAREN_RE.sub(" ", raw_test_name).strip()
        if without_parens:
            candidates.append(without_parens)
            candidates.append(_SPECIMEN_PREFIX_RE.sub("", without_parens).strip())

        for cand in candidates:
            cnorm = _normalize_key(cand)
            if cnorm in self._alias_index:
                entry = self._alias_index[cnorm]
                return LoincMatch(
                    loinc_code=entry.loinc,
                    canonical_name=entry.canonical_name,
                    analyte_key=entry.analyte_key,
                    panel=entry.panel,
                    confidence=0.96,
                    matched_via="normalized_token",
                )

        # Stage 3: rapidfuzz fuzzy matching (only for non-trivial strings >= 3 chars).
        if len(norm) < 3 or not self._alias_keys:
            return None

        best = process.extractOne(
            norm,
            self._alias_keys,
            scorer=fuzz.WRatio,
            score_cutoff=self._fuzzy_cutoff,
        )
        if best is None:
            return None

        matched_key, score, _ = best
        entry = self._alias_index[matched_key]
        return LoincMatch(
            loinc_code=entry.loinc,
            canonical_name=entry.canonical_name,
            analyte_key=entry.analyte_key,
            panel=entry.panel,
            confidence=round(float(score) / 100.0, 4),
            matched_via="rapidfuzz",
        )

    def extract_from_query(self, query: str) -> LoincMatch | None:
        """Extract an exact or word-boundary LOINC alias from a natural-language query.

        Unlike `resolve()` (which uses fuzzy matching for standalone lab row labels), this
        method avoids false fuzzy matches inside multi-word clinical questions and prefers
        the longest exact alias phrase (e.g., 'hemoglobin a1c' over 'hemoglobin').
        """
        if not query or not query.strip():
            return None

        norm = _normalize_key(query)
        if not norm:
            return None

        if norm in self._alias_index:
            entry = self._alias_index[norm]
            return LoincMatch(
                loinc_code=entry.loinc,
                canonical_name=entry.canonical_name,
                analyte_key=entry.analyte_key,
                panel=entry.panel,
                confidence=1.0,
                matched_via="exact_query_alias",
            )

        padded = f" {norm} "
        for key in self._alias_keys_longest_first:
            if f" {key} " in padded:
                entry = self._alias_index[key]
                return LoincMatch(
                    loinc_code=entry.loinc,
                    canonical_name=entry.canonical_name,
                    analyte_key=entry.analyte_key,
                    panel=entry.panel,
                    confidence=0.95,
                    matched_via="query_phrase_alias",
                )
        return None

    def normalize_lab_result(self, lab: LabResult) -> LabResult:
        """Return a copy of LabResult enriched with LOINC code and canonical test name."""
        match = self.resolve(lab.test_name_raw)
        if match is None:
            return lab
        return lab.model_copy(
            update={
                "test_name_normalized": match.canonical_name,
                "loinc_code": match.loinc_code,
                "loinc_confidence": match.confidence,
            }
        )
