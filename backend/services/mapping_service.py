"""
Configurable Institutional Data Mapping Service.
Maps institution-specific SIS/ERP/LMS column headers to canonical UCI benchmark attributes
with explicit scale conversion options (never silently rescaling incompatible grading systems).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from src.schema import EXPECTED_FEATURES, TARGET_COLUMN

# Common institutional ERP/SIS field aliases -> canonical feature name
DEFAULT_INSTITUTIONAL_ALIASES: Dict[str, str] = {
    "admission_score": "Admission grade",
    "entrance_grade": "Admission grade",
    "previous_grade": "Previous qualification (grade)",
    "age": "Age at enrollment",
    "gender_code": "Gender",
    "tuition_paid": "Tuition fees up to date",
    "fee_status": "Tuition fees up to date",
    "has_debt": "Debtor",
    "scholarship": "Scholarship holder",
    "program_code": "Course",
    "sem1_enrolled": "Curricular units 1st sem (enrolled)",
    "sem1_evaluations": "Curricular units 1st sem (evaluations)",
    "sem1_approved": "Curricular units 1st sem (approved)",
    "sem1_credits_passed": "Curricular units 1st sem (approved)",
    "sem1_grade": "Curricular units 1st sem (grade)",
    "sem1_gpa": "Curricular units 1st sem (grade)",
    "sem2_enrolled": "Curricular units 2nd sem (enrolled)",
    "sem2_evaluations": "Curricular units 2nd sem (evaluations)",
    "sem2_approved": "Curricular units 2nd sem (approved)",
    "sem2_credits_passed": "Curricular units 2nd sem (approved)",
    "sem2_grade": "Curricular units 2nd sem (grade)",
    "sem2_gpa": "Curricular units 2nd sem (grade)",
    "outcome": TARGET_COLUMN,
    "status": TARGET_COLUMN,
}


def get_mapping_template() -> Dict[str, Any]:
    return {
        "canonical_features": EXPECTED_FEATURES,
        "target_column": TARGET_COLUMN,
        "supported_grade_scales": ["20_point_native", "10_point_cgpa", "100_point_percentage"],
        "default_aliases": DEFAULT_INSTITUTIONAL_ALIASES,
        "scale_warning": (
            "Grading scale conversion applies linear scaling (x2 for 10-point CGPA, x0.2 for 100-point percentage) "
            "for demonstration schema alignment; local institutional retraining is required before operational use."
        ),
    }


def apply_institutional_mapping(
    df: pd.DataFrame,
    custom_mapping: Optional[Dict[str, str]] = None,
    grade_scale: str = "20_point_native",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Rename institutional columns to canonical schema using explicit custom mapping
    and known aliases, and apply explicit grade scaling if configured.
    """
    out = df.copy()
    rename_map: Dict[str, str] = {}
    allowed_targets = set(EXPECTED_FEATURES) | {TARGET_COLUMN}

    # Explicit user mapping takes precedence over default aliases
    merged_map = dict(DEFAULT_INSTITUTIONAL_ALIASES)
    if custom_mapping:
        for src_col, tgt_col in custom_mapping.items():
            if tgt_col in allowed_targets:
                merged_map[str(src_col).strip()] = tgt_col

    for col in out.columns:
        clean = str(col).strip()
        if clean in allowed_targets:
            continue
        lower_clean = clean.lower()
        if clean in merged_map:
            rename_map[col] = merged_map[clean]
        elif lower_clean in merged_map:
            rename_map[col] = merged_map[lower_clean]

    if rename_map:
        out = out.rename(columns=rename_map)

    scale_factor = 1.0
    if grade_scale == "10_point_cgpa":
        scale_factor = 2.0
    elif grade_scale == "100_point_percentage":
        scale_factor = 0.2
    elif grade_scale != "20_point_native":
        raise ValueError(f"Unsupported grade_scale '{grade_scale}'.")

    if scale_factor != 1.0:
        for g_col in ["Curricular units 1st sem (grade)", "Curricular units 2nd sem (grade)"]:
            if g_col in out.columns:
                out[g_col] = pd.to_numeric(out[g_col], errors="coerce") * scale_factor

    audit = {
        "renamed_columns": rename_map,
        "grade_scale_applied": grade_scale,
        "scale_factor": scale_factor,
        "canonical_columns_present": len([c for c in EXPECTED_FEATURES if c in out.columns]),
    }
    return out, audit
