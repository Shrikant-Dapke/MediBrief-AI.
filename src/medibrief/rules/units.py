"""Deterministic clinical laboratory unit canonicalization and conversion via pint."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pint

_UREG = pint.UnitRegistry()

# Canonical spelling map for common clinical laboratory unit variants.
_UNIT_CANONICAL_MAP: dict[str, str] = {
    "mg/dl": "mg/dL",
    "mg%": "mg/dL",
    "g/dl": "g/dL",
    "gm/dl": "g/dL",
    "gm%": "g/dL",
    "g/l": "g/L",
    "gm/l": "g/L",
    "mmol/l": "mmol/L",
    "meq/l": "mEq/L",
    "umol/l": "umol/L",
    "µmol/l": "umol/L",
    "μmol/l": "umol/L",
    "mcmol/l": "umol/L",
    "u/l": "U/L",
    "iu/l": "U/L",
    "units/l": "U/L",
    "miu/l": "mIU/L",
    "miu/ml": "mIU/mL",
    "uiu/ml": "mIU/L",  # 1 uIU/mL == 1 mIU/L
    "µiu/ml": "mIU/L",
    "μiu/ml": "mIU/L",
    "pg/ml": "pg/mL",
    "ng/l": "pg/mL",  # 1 ng/L == 1 pg/mL
    "pmol/l": "pmol/L",
    "ng/ml": "ng/mL",
    "ug/l": "ng/mL",  # 1 ug/L == 1 ng/mL
    "µg/l": "ng/mL",
    "μg/l": "ng/mL",
    "nmol/l": "nmol/L",
    "ng/dl": "ng/dL",
    "ug/dl": "ug/dL",
    "µg/dl": "ug/dL",
    "μg/dl": "ug/dL",
    "mg/l": "mg/L",
    "%": "%",
    "percent": "%",
    "fl": "fL",
    "pg": "pg",
    "k/ul": "K/uL",
    "k/µl": "K/uL",
    "10^3/ul": "K/uL",
    "10^3/µl": "K/uL",
    "x10^3/ul": "K/uL",
    "10*3/ul": "K/uL",
    "x10^9/l": "K/uL",  # 10^9/L == 10^3/uL == K/uL
    "10^9/l": "K/uL",
    "thou/ul": "K/uL",
    "thousand/ul": "K/uL",
    "cells/ul": "cells/uL",
    "cells/cumm": "cells/uL",
    "/cumm": "cells/uL",
    "/ul": "cells/uL",
    "m/ul": "M/uL",
    "m/µl": "M/uL",
    "10^6/ul": "M/uL",
    "10^6/µl": "M/uL",
    "x10^6/ul": "M/uL",
    "x10^12/l": "M/uL",  # 10^12/L == 10^6/uL == M/uL
    "10^12/l": "M/uL",
    "mill/cumm": "M/uL",
    "million/ul": "M/uL",
    "mm/hr": "mm/hr",
    "mm/1st hr": "mm/hr",
    "sec": "s",
    "seconds": "s",
    "ratio": "ratio",
    "inr": "ratio",
    "ml/min/1.73m2": "mL/min/1.73m2",
    "ml/min/1.73 m2": "mL/min/1.73m2",
}

# Pint expression map for dimensional conversions (mass/volume & molarity).
_PINT_EXPR: dict[str, str] = {
    "mg/dL": "milligram / deciliter",
    "g/dL": "gram / deciliter",
    "g/L": "gram / liter",
    "mg/L": "milligram / liter",
    "ug/dL": "microgram / deciliter",
    "ng/dL": "nanogram / deciliter",
    "ng/mL": "nanogram / milliliter",
    "pg/mL": "picogram / milliliter",
    "mmol/L": "millimole / liter",
    "umol/L": "micromole / liter",
    "nmol/L": "nanomole / liter",
    "pmol/L": "picomole / liter",
}

# Exact clinical molar -> mass conversion multipliers:
# (analyte_key, from_unit, to_unit) -> multiplier (value_to = value_from * factor).
_ANALYTE_CONVERSION_FACTORS: dict[tuple[str, str, str], float] = {
    # Glucose: 1 mmol/L = 18.018 mg/dL
    ("glucose", "mmol/L", "mg/dL"): 18.018,
    # Creatinine: 1 mg/dL = 88.42 umol/L
    ("creatinine", "umol/L", "mg/dL"): 1.0 / 88.42,
    # Cholesterol / LDL / HDL: 1 mmol/L = 38.67 mg/dL
    ("cholesterol", "mmol/L", "mg/dL"): 38.67,
    ("ldl", "mmol/L", "mg/dL"): 38.67,
    ("hdl", "mmol/L", "mg/dL"): 38.67,
    # Triglycerides: 1 mmol/L = 88.57 mg/dL
    ("triglycerides", "mmol/L", "mg/dL"): 88.57,
    # Bilirubin: 1 mg/dL = 17.10 umol/L
    ("bilirubin_total", "umol/L", "mg/dL"): 1.0 / 17.10,
    ("bilirubin_direct", "umol/L", "mg/dL"): 1.0 / 17.10,
    # Calcium: 1 mmol/L = 4.008 mg/dL
    ("calcium", "mmol/L", "mg/dL"): 4.008,
    # Magnesium: 1 mmol/L = 2.431 mg/dL
    ("magnesium", "mmol/L", "mg/dL"): 2.431,
    # BUN: 1 mmol/L = 2.801 mg/dL
    ("bun", "mmol/L", "mg/dL"): 2.801,
    # Uric Acid: 1 mg/dL = 59.48 umol/L
    ("uric_acid", "umol/L", "mg/dL"): 1.0 / 59.48,
    # Vitamin B12: 1 pmol/L = 1.355 pg/mL
    ("vitamin_b12", "pmol/L", "pg/mL"): 1.355,
    # Vitamin D (25-OH): 1 ng/mL = 2.496 nmol/L
    ("vitamin_d", "nmol/L", "ng/mL"): 1.0 / 2.496,
    # Hemoglobin: 1 mmol/L = 1.611 g/dL
    ("hemoglobin", "mmol/L", "g/dL"): 1.611,
}

# Monovalent electrolytes where 1 mEq/L == 1 mmol/L.
_MONOVALENT_ANALYTES: frozenset[str] = frozenset({"potassium", "sodium", "chloride", "bicarbonate"})

_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class UnitConversionResult:
    """Result of deterministic unit conversion (never guesses incompatible dimensions)."""

    converted_value: float | None
    from_unit_canonical: str | None
    to_unit_canonical: str | None
    method: str
    error: str | None = None


def canonicalize_unit(raw_unit: str | None) -> str | None:
    """Normalize a clinical unit string to its canonical representation."""
    if not raw_unit or not raw_unit.strip():
        return None
    cleaned = raw_unit.replace("\u202f", " ").replace("\u00a0", " ").strip()
    compact = _SPACE_RE.sub(" ", cleaned)
    key = compact.lower().replace(" ", "")
    if key in _UNIT_CANONICAL_MAP:
        return _UNIT_CANONICAL_MAP[key]
    spaced_key = compact.lower()
    if spaced_key in _UNIT_CANONICAL_MAP:
        return _UNIT_CANONICAL_MAP[spaced_key]
    return compact


def convert_clinical_value(
    value: float,
    from_unit: str | None,
    to_unit: str | None,
    *,
    analyte_key: str | None = None,
) -> UnitConversionResult:
    """Deterministically convert a laboratory value between compatible clinical units."""
    src = canonicalize_unit(from_unit)
    dst = canonicalize_unit(to_unit)

    if src is None or dst is None:
        return UnitConversionResult(
            converted_value=None,
            from_unit_canonical=src,
            to_unit_canonical=dst,
            method="missing_unit",
            error="Source or target unit is missing; cannot convert safely.",
        )

    if src == dst:
        return UnitConversionResult(
            converted_value=value,
            from_unit_canonical=src,
            to_unit_canonical=dst,
            method="identity",
        )

    # Cell count scaling: 1 K/uL == 1000 cells/uL
    if src == "cells/uL" and dst == "K/uL":
        return UnitConversionResult(value / 1000.0, src, dst, "cell_count_scale")
    if src == "K/uL" and dst == "cells/uL":
        return UnitConversionResult(value * 1000.0, src, dst, "cell_count_scale")

    # Monovalent electrolyte equivalence: 1 mEq/L == 1 mmol/L
    akey = (analyte_key or "").strip().lower()
    if {src, dst} == {"mEq/L", "mmol/L"} and (not akey or akey in _MONOVALENT_ANALYTES):
        return UnitConversionResult(value, src, dst, "monovalent_meq_mmol")

    # Calcium divalent equivalence: 1 mmol/L == 2 mEq/L
    if akey == "calcium" and src == "mEq/L" and dst == "mmol/L":
        return UnitConversionResult(value / 2.0, src, dst, "divalent_meq_mmol")
    if akey == "calcium" and src == "mmol/L" and dst == "mEq/L":
        return UnitConversionResult(value * 2.0, src, dst, "divalent_meq_mmol")

    # Dimensional conversion via pint (e.g., g/L <-> g/dL, ng/mL <-> pg/mL, umol/L <-> mmol/L).
    if src in _PINT_EXPR and dst in _PINT_EXPR:
        try:
            qty = value * _UREG(_PINT_EXPR[src])
            converted = float(qty.to(_PINT_EXPR[dst]).magnitude)
            return UnitConversionResult(converted, src, dst, "pint_dimensional")
        except pint.DimensionalityError:
            pass

    # Analyte-specific molar <-> mass conversion (requires known molecular weight).
    if akey:
        direct = _ANALYTE_CONVERSION_FACTORS.get((akey, src, dst))
        if direct is not None:
            return UnitConversionResult(value * direct, src, dst, "analyte_molar_mass")
        inverse = _ANALYTE_CONVERSION_FACTORS.get((akey, dst, src))
        if inverse is not None and inverse != 0.0:
            return UnitConversionResult(value / inverse, src, dst, "analyte_molar_mass")

        # Two-step bridge: e.g., g/L -> g/dL -> mmol/L or mmol/L -> mg/dL -> mg/L.
        for (k_a, k_src, k_dst), factor in _ANALYTE_CONVERSION_FACTORS.items():
            if k_a != akey:
                continue
            # Try converting src -> k_src via pint, then factor -> k_dst, then pint -> dst
            if all(u in _PINT_EXPR for u in (src, k_src, k_dst, dst)):
                try:
                    step1 = float((value * _UREG(_PINT_EXPR[src])).to(_PINT_EXPR[k_src]).magnitude)
                    step2 = step1 * factor
                    step3 = float((step2 * _UREG(_PINT_EXPR[k_dst])).to(_PINT_EXPR[dst]).magnitude)
                    return UnitConversionResult(step3, src, dst, "pint_plus_analyte_molar")
                except pint.DimensionalityError:
                    pass
                try:
                    step1 = float((value * _UREG(_PINT_EXPR[src])).to(_PINT_EXPR[k_dst]).magnitude)
                    step2 = step1 / factor
                    step3 = float((step2 * _UREG(_PINT_EXPR[k_src])).to(_PINT_EXPR[dst]).magnitude)
                    return UnitConversionResult(step3, src, dst, "pint_plus_analyte_molar")
                except pint.DimensionalityError:
                    pass

    return UnitConversionResult(
        converted_value=None,
        from_unit_canonical=src,
        to_unit_canonical=dst,
        method="incompatible",
        error=(
            f"Cannot deterministically convert '{src}' to '{dst}' "
            f"for analyte '{akey or 'unknown'}'."
        ),
    )
