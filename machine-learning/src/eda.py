"""
Comprehensive Exploratory Data Analysis & Data Quality Audit Script
for the UCI Predict Students' Dropout and Academic Success Dataset.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ML_DIR = os.path.join(BASE_DIR, "machine-learning")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from src.schema import (
    EXPECTED_FEATURES,
    FEATURE_SPECS,
    FEATURE_SPEC_MAP,
    TARGET_CLASSES,
    TARGET_COLUMN,
    export_data_dictionary,
    normalize_dataframe_columns,
)

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "data.csv")
DATA_DICT_OUT = os.path.join(BASE_DIR, "dataset", "data_dictionary.json")
REPORTS_DIR = os.path.join(ML_DIR, "reports")
AUDIT_OUT = os.path.join(REPORTS_DIR, "dataset_audit.json")


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_dataset_audit(dataset_path: str = DATASET_PATH) -> Dict[str, Any]:
    os.makedirs(REPORTS_DIR, exist_ok=True)
    raw_df = pd.read_csv(dataset_path, sep=";")
    raw_cols = list(raw_df.columns)
    df = normalize_dataframe_columns(raw_df)

    dirty_columns = [repr(c) for c in raw_cols if c != c.strip() or "\t" in c]
    missing_cols = [c for c in EXPECTED_FEATURES if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_FEATURES and c != TARGET_COLUMN]

    total_rows = int(len(df))
    exact_duplicates = int(df.duplicated().sum())
    feature_duplicates = int(df[EXPECTED_FEATURES].duplicated().sum())
    total_missing = int(df.isna().sum().sum())

    # Target distribution
    target_counts = df[TARGET_COLUMN].value_counts().to_dict()
    target_distribution = {
        cls: {
            "count": int(target_counts.get(cls, 0)),
            "percentage": round(float(target_counts.get(cls, 0)) / total_rows * 100.0, 2),
        }
        for cls in TARGET_CLASSES
    }

    # Feature profiles, outliers (IQR on numeric), and valid categories
    feature_profiles: List[Dict[str, Any]] = []
    high_cardinality_nominals: List[str] = []
    for spec in FEATURE_SPECS:
        col = spec["name"]
        s = df[col]
        profile: Dict[str, Any] = {
            "name": col,
            "type": spec["type"],
            "category": spec["category"],
            "checkpoint": spec["checkpoint"],
            "sensitive": spec["sensitive"],
            "missing_count": int(s.isna().sum()),
            "nunique": int(s.nunique()),
            "min": float(s.min()),
            "max": float(s.max()),
        }
        if spec["type"] in ("numeric", "ordinal"):
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
            profile.update({
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "median": round(float(s.median()), 3),
                "q1": round(q1, 3),
                "q3": round(q3, 3),
                "iqr_outlier_count": outliers,
                "iqr_outlier_pct": round(outliers / total_rows * 100.0, 2),
            })
        else:
            val_counts = {str(int(k)): int(v) for k, v in s.value_counts().to_dict().items()}
            profile["allowed_values"] = sorted([int(x) for x in s.unique()])
            profile["top_value_counts"] = dict(list(val_counts.items())[:10])
            if spec["type"] == "nominal" and s.nunique() >= 15:
                high_cardinality_nominals.append(col)
        feature_profiles.append(profile)

    # Multicollinearity check among numeric/ordinal/binary features
    num_cols = [s["name"] for s in FEATURE_SPECS if s["type"] in ("numeric", "ordinal", "binary")]
    corr_matrix = df[num_cols].corr().abs()
    high_corr_pairs: List[Dict[str, Any]] = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            val = float(corr_matrix.iloc[i, j])
            if val >= 0.70:
                high_corr_pairs.append({
                    "feature_a": num_cols[i],
                    "feature_b": num_cols[j],
                    "abs_pearson_r": round(val, 4),
                })
    high_corr_pairs.sort(key=lambda x: x["abs_pearson_r"], reverse=True)

    # Target point-biserial correlations (Graduate=1 vs Dropout=0)
    sub_gd = df[df[TARGET_COLUMN].isin(["Graduate", "Dropout"])].copy()
    sub_gd["_y"] = (sub_gd[TARGET_COLUMN] == "Graduate").astype(int)
    target_correlations: List[Dict[str, Any]] = []
    for col in num_cols:
        r = float(sub_gd[col].corr(sub_gd["_y"]))
        if not np.isnan(r):
            target_correlations.append({
                "feature": col,
                "correlation": round(r, 4),
                "abs_correlation": round(abs(r), 4),
                "checkpoint": FEATURE_SPEC_MAP[col]["checkpoint"],
            })
    target_correlations.sort(key=lambda x: x["abs_correlation"], reverse=True)

    # Subgroup outcome disparities (Sensitive attributes)
    subgroup_rates: Dict[str, Any] = {}
    for col, labels in [("Gender", {0: "Female", 1: "Male"}), ("Scholarship holder", {0: "No", 1: "Yes"}), ("International", {0: "No", 1: "Yes"}), ("Tuition fees up to date", {0: "Overdue (0)", 1: "Up to date (1)"})]:
        ct = pd.crosstab(df[col], df[TARGET_COLUMN], normalize="index") * 100.0
        counts = df[col].value_counts().to_dict()
        subgroup_rates[col] = {
            labels.get(int(k), str(k)): {
                "count": int(counts.get(k, 0)),
                "dropout_pct": round(float(ct.loc[k, "Dropout"]), 2) if "Dropout" in ct.columns else 0.0,
                "enrolled_pct": round(float(ct.loc[k, "Enrolled"]), 2) if "Enrolled" in ct.columns else 0.0,
                "graduate_pct": round(float(ct.loc[k, "Graduate"]), 2) if "Graduate" in ct.columns else 0.0,
            }
            for k in ct.index
        }

    # Domain consistency checks
    domain_checks = {
        "sem1_approved_gt_enrolled": int((df["Curricular units 1st sem (approved)"] > df["Curricular units 1st sem (enrolled)"]).sum()),
        "sem2_approved_gt_enrolled": int((df["Curricular units 2nd sem (approved)"] > df["Curricular units 2nd sem (enrolled)"]).sum()),
        "sem1_enrolled_zero_count": int((df["Curricular units 1st sem (enrolled)"] == 0).sum()),
        "sem2_enrolled_zero_count": int((df["Curricular units 2nd sem (enrolled)"] == 0).sum()),
        "sem1_grade_zero_count": int((df["Curricular units 1st sem (grade)"] == 0).sum()),
        "sem2_grade_zero_count": int((df["Curricular units 2nd sem (grade)"] == 0).sum()),
    }

    audit = {
        "dataset_name": "Predict Students' Dropout and Academic Success",
        "origin": "UCI Machine Learning Repository (Dataset ID 697; Realinho et al., 2022)",
        "license": "CC BY 4.0",
        "dataset_sha256": compute_file_sha256(dataset_path),
        "shape": {"rows": total_rows, "columns": int(df.shape[1]), "features": len(EXPECTED_FEATURES)},
        "schema_integrity": {
            "dirty_raw_columns": dirty_columns,
            "missing_expected_features": missing_cols,
            "unexpected_columns": extra_cols,
            "total_missing_cells": total_missing,
            "exact_duplicate_rows": exact_duplicates,
            "feature_duplicate_rows": feature_duplicates,
        },
        "target_distribution": target_distribution,
        "class_imbalance_ratio_max_min": round(
            max(v["count"] for v in target_distribution.values()) / max(1, min(v["count"] for v in target_distribution.values())),
            2,
        ),
        "high_cardinality_nominals": high_cardinality_nominals,
        "high_multicollinearity_pairs_r_gte_070": high_corr_pairs,
        "top_target_correlations": target_correlations[:15],
        "subgroup_outcome_rates": subgroup_rates,
        "domain_consistency_checks": domain_checks,
        "feature_profiles": feature_profiles,
        "known_limitations": [
            "Data originates from a Portuguese polytechnic higher education institution (2008-2019 cohorts); external validation is mandatory before applying to other geographies or grading systems.",
            "Enrolled (17.95%) represents censored/in-progress students whose final outcome is unresolved, creating label overlap with both Dropout and Graduate.",
            "Numeric grades use the Portuguese 0-20 semester scale and 0-200 admission scale.",
            "No temporal enrollment year timestamp column exists in the public CSV, preventing chronological cohort splitting.",
        ],
    }

    with open(AUDIT_OUT, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # Also save authoritative data dictionary JSON
    data_dict = {
        "dataset_name": audit["dataset_name"],
        "origin": audit["origin"],
        "license": audit["license"],
        "dataset_sha256": audit["dataset_sha256"],
        "total_records": total_rows,
        "total_features": len(EXPECTED_FEATURES),
        "target_column": TARGET_COLUMN,
        "target_classes": TARGET_CLASSES,
        "features": export_data_dictionary(),
    }
    with open(DATA_DICT_OUT, "w", encoding="utf-8") as f:
        json.dump(data_dict, f, indent=2)

    return audit


if __name__ == "__main__":
    report = run_dataset_audit()
    print(f"Dataset SHA256: {report['dataset_sha256'][:16]}...")
    print(f"Rows: {report['shape']['rows']}, Features: {report['shape']['features']}")
    print(f"Missing cells: {report['schema_integrity']['total_missing_cells']}, Exact duplicates: {report['schema_integrity']['exact_duplicate_rows']}, Feature duplicates: {report['schema_integrity']['feature_duplicate_rows']}")
    print(f"High multicollinearity pairs (>=0.70): {len(report['high_multicollinearity_pairs_r_gte_070'])}")
    for p in report["high_multicollinearity_pairs_r_gte_070"][:5]:
        print("  ", p)
    print(f"Audit written to {AUDIT_OUT}")
    print(f"Data dictionary written to {DATA_DICT_OUT}")
