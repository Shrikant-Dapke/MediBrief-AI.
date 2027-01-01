"""Deterministic critical/panic laboratory value evaluator loaded from YAML (SAFE-05)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from medibrief.extract.schemas import Comparator, LabFlag
from medibrief.rules.units import canonicalize_unit, convert_clinical_value

DEFAULT_CRITICAL_VALUES_PATH = Path(__file__).resolve().parent / "critical_values.yaml"


class CriticalValueRule(BaseModel):
    """Single deterministic critical-value threshold rule."""

    id: str
    loinc_codes: list[str] = Field(default_factory=list)
    analyte_key: str
    canonical_name: str
    unit: str
    critical_low: float | None = None
    critical_high: float | None = None


class CriticalEvaluation(BaseModel):
    """Outcome of checking a lab measurement against critical_values.yaml."""

    is_critical: bool = False
    flag: LabFlag | None = None
    rule_id: str | None = None
    detail: str | None = None


class CriticalValueChecker:
    """Checks normalized lab measurements against critical_values.yaml using pint conversion."""

    def __init__(self, *, rules_path: Path = DEFAULT_CRITICAL_VALUES_PATH) -> None:
        raw: dict[str, Any] = yaml.safe_load(rules_path.read_text(encoding="utf-8")) or {}
        self._rules: list[CriticalValueRule] = [
            CriticalValueRule.model_validate(item) for item in (raw.get("rules") or [])
        ]
        self._by_loinc: dict[str, CriticalValueRule] = {}
        self._by_analyte: dict[str, CriticalValueRule] = {}
        for rule in self._rules:
            for code in rule.loinc_codes:
                self._by_loinc[code] = rule
            self._by_analyte[rule.analyte_key.lower()] = rule

    def find_rule(
        self,
        *,
        loinc_code: str | None = None,
        analyte_key: str | None = None,
    ) -> CriticalValueRule | None:
        if loinc_code and loinc_code.strip() in self._by_loinc:
            return self._by_loinc[loinc_code.strip()]
        if analyte_key and analyte_key.strip().lower() in self._by_analyte:
            return self._by_analyte[analyte_key.strip().lower()]
        return None

    def evaluate(
        self,
        *,
        numeric_value: float | None,
        comparator: Comparator | None,
        unit_raw: str | None,
        loinc_code: str | None = None,
        analyte_key: str | None = None,
    ) -> CriticalEvaluation:
        """Return CriticalEvaluation if value crosses a critical low or critical high threshold."""
        if numeric_value is None:
            return CriticalEvaluation()

        rule = self.find_rule(loinc_code=loinc_code, analyte_key=analyte_key)
        if rule is None:
            return CriticalEvaluation()

        eval_val = numeric_value
        rule_unit = canonicalize_unit(rule.unit)
        src_unit = canonicalize_unit(unit_raw)

        # For dimensionless ratio tests (e.g., INR), missing unit is acceptable.
        if rule_unit != "ratio":
            if src_unit is None:
                return CriticalEvaluation()
            if src_unit != rule_unit:
                conv = convert_clinical_value(
                    numeric_value,
                    src_unit,
                    rule_unit,
                    analyte_key=rule.analyte_key,
                )
                if conv.converted_value is None:
                    return CriticalEvaluation()
                eval_val = conv.converted_value

        if rule.critical_low is not None:
            if (
                (comparator in (None, Comparator.EQ, Comparator.LT, Comparator.LTE))
                and eval_val <= rule.critical_low
            ):
                return CriticalEvaluation(
                    is_critical=True,
                    flag=LabFlag.CRITICAL_LOW,
                    rule_id=rule.id,
                    detail=(
                        f"{rule.canonical_name} ({eval_val:g} {rule.unit}) meets or is below "
                        f"critical low threshold ({rule.critical_low:g} {rule.unit})."
                    ),
                )

        if rule.critical_high is not None:
            if (
                (comparator in (None, Comparator.EQ, Comparator.GT, Comparator.GTE))
                and eval_val >= rule.critical_high
            ):
                return CriticalEvaluation(
                    is_critical=True,
                    flag=LabFlag.CRITICAL_HIGH,
                    rule_id=rule.id,
                    detail=(
                        f"{rule.canonical_name} ({eval_val:g} {rule.unit}) meets or exceeds "
                        f"critical high threshold ({rule.critical_high:g} {rule.unit})."
                    ),
                )

        return CriticalEvaluation()
