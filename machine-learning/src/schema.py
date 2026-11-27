"""
Authoritative Data Dictionary, Feature Schema, and Temporal Checkpoints
for the UCI Predict Students' Dropout and Academic Success Dataset.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

TARGET_COLUMN = "Target"
TARGET_CLASSES = ["Dropout", "Enrolled", "Graduate"]
BINARY_TARGET_CLASSES = ["Not Dropout", "Dropout"]

CHECKPOINT_ADMISSION = "admission"
CHECKPOINT_SEM1 = "semester_1"
CHECKPOINT_SEM2 = "semester_2"
CHECKPOINTS = [CHECKPOINT_ADMISSION, CHECKPOINT_SEM1, CHECKPOINT_SEM2]

CHECKPOINT_LABELS = {
    CHECKPOINT_ADMISSION: "Stage A: Admission / Enrollment",
    CHECKPOINT_SEM1: "Stage B: End of 1st Semester",
    CHECKPOINT_SEM2: "Stage C: End of 2nd Semester",
}

DEFAULT_CLUSTERING_FEATURES = [
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
]

COURSE_CODE_MAP = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (Evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equiniculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising & Marketing Management",
    9773: "Journalism & Communication",
    9853: "Basic Education",
    9991: "Management (Evening)",
}

MARITAL_STATUS_MAP = {
    1: "Single",
    2: "Married",
    3: "Widower",
    4: "Divorced",
    5: "Facto Union",
    6: "Separated",
}

# Authoritative 36-feature specification ordered canonically
FEATURE_SPECS: List[Dict[str, Any]] = [
    {
        "name": "Marital status",
        "type": "nominal",
        "category": "demographic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": True,
        "min": 1,
        "max": 6,
        "description": "Student marital status code (1=Single, 2=Married, 3=Widower, 4=Divorced, 5=Facto Union, 6=Separated).",
        "code_labels": MARITAL_STATUS_MAP,
    },
    {
        "name": "Application mode",
        "type": "nominal",
        "category": "academic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 1,
        "max": 57,
        "description": "Admission application pathway/regime code (general contingent, transfer, over-23, international, etc.).",
    },
    {
        "name": "Application order",
        "type": "ordinal",
        "category": "academic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 0,
        "max": 9,
        "description": "Preference ranking of the chosen degree program during application (0=first/special, 1=1st choice up to 9).",
    },
    {
        "name": "Course",
        "type": "nominal",
        "category": "academic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 33,
        "max": 9991,
        "description": "Degree program code enrolled by the student.",
        "code_labels": COURSE_CODE_MAP,
    },
    {
        "name": "Daytime/evening attendance",
        "type": "binary",
        "category": "academic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 0,
        "max": 1,
        "description": "Class schedule shift (1=Daytime, 0=Evening).",
    },
    {
        "name": "Previous qualification",
        "type": "nominal",
        "category": "academic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 1,
        "max": 43,
        "description": "Prior educational credential type before higher education enrollment.",
    },
    {
        "name": "Previous qualification (grade)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 0.0,
        "max": 200.0,
        "description": "Grade from previous qualification on 0-200 scale.",
    },
    {
        "name": "Nacionality",
        "type": "nominal",
        "category": "demographic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": True,
        "min": 1,
        "max": 109,
        "description": "Country of citizenship code (UCI spelling preserved for schema compatibility).",
    },
    {
        "name": "Mother's qualification",
        "type": "nominal",
        "category": "socio_economic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": True,
        "min": 1,
        "max": 44,
        "description": "Highest educational attainment code of the student's mother.",
    },
    {
        "name": "Father's qualification",
        "type": "nominal",
        "category": "socio_economic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": True,
        "min": 1,
        "max": 44,
        "description": "Highest educational attainment code of the student's father.",
    },
    {
        "name": "Mother's occupation",
        "type": "nominal",
        "category": "socio_economic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": True,
        "min": 0,
        "max": 195,
        "description": "Occupational classification code of the student's mother.",
    },
    {
        "name": "Father's occupation",
        "type": "nominal",
        "category": "socio_economic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": True,
        "min": 0,
        "max": 195,
        "description": "Occupational classification code of the student's father.",
    },
    {
        "name": "Admission grade",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 0.0,
        "max": 200.0,
        "description": "University entrance admission score on 0-200 scale.",
    },
    {
        "name": "Displaced",
        "type": "binary",
        "category": "demographic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 0,
        "max": 1,
        "description": "Indicates whether student relocated from home district to attend university (1=Yes, 0=No).",
    },
    {
        "name": "Educational special needs",
        "type": "binary",
        "category": "demographic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": True,
        "min": 0,
        "max": 1,
        "description": "Registered special educational support need (1=Yes, 0=No).",
    },
    {
        "name": "Debtor",
        "type": "binary",
        "category": "financial",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 0,
        "max": 1,
        "description": "Institutional debt indicator (1=Debtor, 0=No debt). Note: recorded in institutional registry; may update across terms.",
    },
    {
        "name": "Tuition fees up to date",
        "type": "binary",
        "category": "financial",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 0,
        "max": 1,
        "description": "Tuition payment standing (1=Up to date, 0=Overdue). Note: reflects standing at latest administrative record.",
    },
    {
        "name": "Gender",
        "type": "binary",
        "category": "demographic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": True,
        "min": 0,
        "max": 1,
        "description": "Recorded sex (1=Male, 0=Female).",
    },
    {
        "name": "Scholarship holder",
        "type": "binary",
        "category": "financial",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 0,
        "max": 1,
        "description": "Institutional or government scholarship status (1=Yes, 0=No).",
    },
    {
        "name": "Age at enrollment",
        "type": "numeric",
        "category": "demographic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": True,
        "min": 15,
        "max": 90,
        "description": "Chronological age at initial enrollment in years.",
    },
    {
        "name": "International",
        "type": "binary",
        "category": "demographic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": True,
        "min": 0,
        "max": 1,
        "description": "International student status (1=Yes, 0=No).",
    },
    {
        "name": "Curricular units 1st sem (credited)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM1,
        "sensitive": False,
        "min": 0,
        "max": 35,
        "description": "1st semester curricular units credited from prior studies.",
    },
    {
        "name": "Curricular units 1st sem (enrolled)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM1,
        "sensitive": False,
        "min": 0,
        "max": 35,
        "description": "Number of curricular units enrolled in 1st semester.",
    },
    {
        "name": "Curricular units 1st sem (evaluations)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM1,
        "sensitive": False,
        "min": 0,
        "max": 60,
        "description": "Number of evaluation attempts in 1st semester.",
    },
    {
        "name": "Curricular units 1st sem (approved)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM1,
        "sensitive": False,
        "min": 0,
        "max": 35,
        "description": "Number of curricular units passed/approved in 1st semester.",
    },
    {
        "name": "Curricular units 1st sem (grade)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM1,
        "sensitive": False,
        "min": 0.0,
        "max": 20.0,
        "description": "Average grade across 1st semester approved/evaluated units on 0-20 scale.",
    },
    {
        "name": "Curricular units 1st sem (without evaluations)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM1,
        "sensitive": False,
        "min": 0,
        "max": 35,
        "description": "Number of 1st semester units enrolled without evaluation attempts.",
    },
    {
        "name": "Curricular units 2nd sem (credited)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM2,
        "sensitive": False,
        "min": 0,
        "max": 35,
        "description": "2nd semester curricular units credited from prior studies.",
    },
    {
        "name": "Curricular units 2nd sem (enrolled)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM2,
        "sensitive": False,
        "min": 0,
        "max": 35,
        "description": "Number of curricular units enrolled in 2nd semester.",
    },
    {
        "name": "Curricular units 2nd sem (evaluations)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM2,
        "sensitive": False,
        "min": 0,
        "max": 60,
        "description": "Number of evaluation attempts in 2nd semester.",
    },
    {
        "name": "Curricular units 2nd sem (approved)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM2,
        "sensitive": False,
        "min": 0,
        "max": 35,
        "description": "Number of curricular units passed/approved in 2nd semester.",
    },
    {
        "name": "Curricular units 2nd sem (grade)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM2,
        "sensitive": False,
        "min": 0.0,
        "max": 20.0,
        "description": "Average grade across 2nd semester approved/evaluated units on 0-20 scale.",
    },
    {
        "name": "Curricular units 2nd sem (without evaluations)",
        "type": "numeric",
        "category": "academic",
        "checkpoint": CHECKPOINT_SEM2,
        "sensitive": False,
        "min": 0,
        "max": 35,
        "description": "Number of 2nd semester units enrolled without evaluation attempts.",
    },
    {
        "name": "Unemployment rate",
        "type": "numeric",
        "category": "macro_economic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": 0.0,
        "max": 50.0,
        "description": "Regional unemployment percentage (%) at enrollment period.",
    },
    {
        "name": "Inflation rate",
        "type": "numeric",
        "category": "macro_economic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": -10.0,
        "max": 50.0,
        "description": "National inflation rate (%) at enrollment period.",
    },
    {
        "name": "GDP",
        "type": "numeric",
        "category": "macro_economic",
        "checkpoint": CHECKPOINT_ADMISSION,
        "sensitive": False,
        "min": -20.0,
        "max": 20.0,
        "description": "Annual Gross Domestic Product growth rate (%) at enrollment period.",
    },
]

EXPECTED_FEATURES: List[str] = [spec["name"] for spec in FEATURE_SPECS]
FEATURE_SPEC_MAP: Dict[str, Dict[str, Any]] = {spec["name"]: spec for spec in FEATURE_SPECS}


def _checkpoint_rank(checkpoint: str) -> int:
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"Invalid checkpoint '{checkpoint}'. Expected one of {CHECKPOINTS}.")
    return CHECKPOINTS.index(checkpoint)


def get_features_for_checkpoint(checkpoint: str = CHECKPOINT_SEM2, include_sensitive: bool = True) -> List[str]:
    rank = _checkpoint_rank(checkpoint)
    return [
        spec["name"]
        for spec in FEATURE_SPECS
        if CHECKPOINTS.index(spec["checkpoint"]) <= rank
        and (include_sensitive or not spec["sensitive"])
    ]


def get_features_by_type(checkpoint: str = CHECKPOINT_SEM2, include_sensitive: bool = True) -> Dict[str, List[str]]:
    allowed = set(get_features_for_checkpoint(checkpoint, include_sensitive=include_sensitive))
    grouped: Dict[str, List[str]] = {"numeric": [], "ordinal": [], "nominal": [], "binary": []}
    for spec in FEATURE_SPECS:
        if spec["name"] in allowed:
            grouped[spec["type"]].append(spec["name"])
    return grouped


def get_numeric_and_ordinal_features(checkpoint: str = CHECKPOINT_SEM2, include_sensitive: bool = True) -> List[str]:
    grouped = get_features_by_type(checkpoint, include_sensitive=include_sensitive)
    return grouped["numeric"] + grouped["ordinal"]


def get_nominal_features(checkpoint: str = CHECKPOINT_SEM2, include_sensitive: bool = True) -> List[str]:
    return get_features_by_type(checkpoint, include_sensitive=include_sensitive)["nominal"]


def get_binary_features(checkpoint: str = CHECKPOINT_SEM2, include_sensitive: bool = True) -> List[str]:
    return get_features_by_type(checkpoint, include_sensitive=include_sensitive)["binary"]


def get_sensitive_features(checkpoint: str = CHECKPOINT_SEM2) -> List[str]:
    allowed = set(get_features_for_checkpoint(checkpoint, include_sensitive=True))
    return [spec["name"] for spec in FEATURE_SPECS if spec["name"] in allowed and spec["sensitive"]]


def normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().replace("\t", "") for c in df.columns]
    return df


def validate_student_payload(
    payload: Dict[str, Any],
    checkpoint: str = CHECKPOINT_SEM2,
    require_minimum_features: int = 3,
) -> Tuple[Dict[str, Optional[float]], List[str], List[str], List[str]]:
    """
    Validate and coerce an individual student input payload for a specific checkpoint.

    Returns:
        cleaned_record: Dict mapping checkpoint features to float or None (if missing).
        errors: Hard validation errors (out-of-range, invalid types, domain violations).
        warnings: Soft advisory warnings (e.g., missing features that trigger imputation).
        missing_features: List of checkpoint features omitted or null.
    """
    allowed_features = get_features_for_checkpoint(checkpoint)
    cleaned: Dict[str, Optional[float]] = {}
    errors: List[str] = []
    warnings: List[str] = []
    missing_features: List[str] = []

    provided_count = 0
    for feat in allowed_features:
        spec = FEATURE_SPEC_MAP[feat]
        raw_val = payload.get(feat)
        if raw_val is None or raw_val == "":
            cleaned[feat] = None
            missing_features.append(feat)
            continue

        try:
            num_val = float(raw_val)
        except (ValueError, TypeError):
            errors.append(f"Feature '{feat}' must be numeric (received '{raw_val}').")
            cleaned[feat] = None
            continue

        if pd.isna(num_val):
            cleaned[feat] = None
            missing_features.append(feat)
            continue

        provided_count += 1
        min_v = spec.get("min")
        max_v = spec.get("max")
        if min_v is not None and num_val < min_v:
            errors.append(f"Feature '{feat}' value {num_val} is below minimum {min_v}.")
        if max_v is not None and num_val > max_v:
            errors.append(f"Feature '{feat}' value {num_val} exceeds maximum {max_v}.")

        if spec["type"] in ("binary", "nominal", "ordinal"):
            if not float(num_val).is_integer():
                errors.append(f"Categorical/discrete feature '{feat}' must be an integer (received {num_val}).")
            else:
                num_val = int(num_val)
                if spec["type"] == "binary" and num_val not in (0, 1):
                    errors.append(f"Binary feature '{feat}' must be 0 or 1 (received {num_val}).")

        cleaned[feat] = num_val

    if provided_count < require_minimum_features:
        errors.append(
            f"Insufficient input features provided ({provided_count}). At least {require_minimum_features} valid attributes for '{checkpoint}' are required."
        )

    # Cross-field domain consistency rules verified on UCI dataset
    for sem_label in (["1st sem"] if checkpoint == CHECKPOINT_SEM1 else (["1st sem", "2nd sem"] if checkpoint == CHECKPOINT_SEM2 else [])):
        enr = cleaned.get(f"Curricular units {sem_label} (enrolled)")
        app = cleaned.get(f"Curricular units {sem_label} (approved)")
        wo = cleaned.get(f"Curricular units {sem_label} (without evaluations)")
        grd = cleaned.get(f"Curricular units {sem_label} (grade)")

        if enr is not None and app is not None and app > enr:
            errors.append(
                f"Domain violation in {sem_label}: approved units ({int(app)}) cannot exceed enrolled units ({int(enr)})."
            )
        if enr is not None and wo is not None and wo > enr:
            errors.append(
                f"Domain violation in {sem_label}: units without evaluations ({int(wo)}) cannot exceed enrolled units ({int(enr)})."
            )
        if app is not None and app > 0 and grd is not None and grd < 10.0:
            warnings.append(
                f"Unusual academic record in {sem_label}: {int(app)} units approved with average grade {grd} (< 10.0 passing threshold)."
            )

    if len(missing_features) > 0:
        warnings.append(
            f"{len(missing_features)} of {len(allowed_features)} checkpoint attributes were omitted and imputed using training cohort statistics; uncertainty is elevated."
        )

    return cleaned, errors, warnings, missing_features


def export_data_dictionary() -> List[Dict[str, Any]]:
    """Return full authoritative data dictionary."""
    return [dict(spec) for spec in FEATURE_SPECS]
