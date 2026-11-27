"""
Checkpoint-Aware Domain Feature Engineering Transformer.
Zero target leakage: uses strictly deterministic row-wise calculations
limited to attributes available at the target prediction checkpoint.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.schema import (
    CHECKPOINT_ADMISSION,
    CHECKPOINT_SEM1,
    CHECKPOINT_SEM2,
    CHECKPOINTS,
    get_features_for_checkpoint,
)


def _safe_divide(num: pd.Series, denom: pd.Series) -> pd.Series:
    num_arr = pd.to_numeric(num, errors="coerce").to_numpy(dtype=float)
    den_arr = pd.to_numeric(denom, errors="coerce").to_numpy(dtype=float)
    valid = (den_arr > 0) & (~np.isnan(num_arr)) & (~np.isnan(den_arr))
    out = np.divide(num_arr, den_arr, out=np.zeros_like(num_arr, dtype=float), where=valid)
    return pd.Series(out, index=num.index)


def get_engineered_feature_names(checkpoint: str = CHECKPOINT_SEM2, enable_engineering: bool = True) -> List[str]:
    if not enable_engineering:
        return []
    rank = CHECKPOINTS.index(checkpoint)
    names = [
        "admission_prev_grade_diff",
        "financial_stress_flag",
        "non_traditional_age_flag",
    ]
    if rank >= 1:
        names.extend([
            "sem1_approval_rate",
            "sem1_eval_attempt_rate",
            "sem1_eval_success_rate",
            "sem1_unassessed_ratio",
            "sem1_failed_units",
            "sem1_grade_zero_flag",
        ])
    if rank >= 2:
        names.extend([
            "sem2_approval_rate",
            "sem2_eval_success_rate",
            "sem2_unassessed_ratio",
            "sem2_failed_units",
            "sem2_grade_zero_flag",
            "grade_progression",
            "approved_progression",
            "total_units_approved",
            "total_units_enrolled",
            "overall_completion_rate",
        ])
    return names


class AcademicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic, checkpoint-safe feature engineering for student academic records."""

    def __init__(
        self,
        checkpoint: str = CHECKPOINT_SEM2,
        enable_engineering: bool = True,
        include_sensitive: bool = True,
    ):
        self.checkpoint = checkpoint
        self.enable_engineering = enable_engineering
        self.include_sensitive = include_sensitive

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        self.base_features_ = get_features_for_checkpoint(
            self.checkpoint, include_sensitive=self.include_sensitive
        )
        self.engineered_features_ = get_engineered_feature_names(
            self.checkpoint, enable_engineering=self.enable_engineering
        )
        # Note: non_traditional_age_flag depends on sensitive feature Age at enrollment
        if self.enable_engineering and not self.include_sensitive:
            self.engineered_features_ = [
                f for f in self.engineered_features_ if f != "non_traditional_age_flag"
            ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.base_features_)

        df = X.copy()
        for col in self.base_features_:
            if col not in df.columns:
                df[col] = np.nan

        df = df[self.base_features_]
        if not self.enable_engineering:
            return df

        rank = CHECKPOINTS.index(self.checkpoint)

        # Stage A: Admission features
        adm_g = pd.to_numeric(df["Admission grade"], errors="coerce")
        prev_g = pd.to_numeric(df["Previous qualification (grade)"], errors="coerce")
        df["admission_prev_grade_diff"] = (adm_g - prev_g).fillna(0.0)

        debtor = pd.to_numeric(df["Debtor"], errors="coerce").fillna(0.0)
        tuition = pd.to_numeric(df["Tuition fees up to date"], errors="coerce").fillna(1.0)
        df["financial_stress_flag"] = ((debtor == 1) | (tuition == 0)).astype(float)

        if self.include_sensitive and "Age at enrollment" in df.columns:
            age = pd.to_numeric(df["Age at enrollment"], errors="coerce").fillna(20.0)
            df["non_traditional_age_flag"] = (age >= 25).astype(float)

        # Stage B: Semester 1 features
        if rank >= 1:
            s1_enr = pd.to_numeric(df["Curricular units 1st sem (enrolled)"], errors="coerce").fillna(0.0)
            s1_evl = pd.to_numeric(df["Curricular units 1st sem (evaluations)"], errors="coerce").fillna(0.0)
            s1_app = pd.to_numeric(df["Curricular units 1st sem (approved)"], errors="coerce").fillna(0.0)
            s1_grd = pd.to_numeric(df["Curricular units 1st sem (grade)"], errors="coerce").fillna(0.0)
            s1_wo = pd.to_numeric(df["Curricular units 1st sem (without evaluations)"], errors="coerce").fillna(0.0)

            df["sem1_approval_rate"] = _safe_divide(s1_app, s1_enr)
            df["sem1_eval_attempt_rate"] = _safe_divide(s1_evl, s1_enr)
            df["sem1_eval_success_rate"] = _safe_divide(s1_app, s1_evl)
            df["sem1_unassessed_ratio"] = _safe_divide(s1_wo, s1_enr)
            df["sem1_failed_units"] = np.maximum(0.0, s1_enr - s1_app)
            df["sem1_grade_zero_flag"] = (s1_grd == 0).astype(float)

        # Stage C: Semester 2 features
        if rank >= 2:
            s1_enr = pd.to_numeric(df["Curricular units 1st sem (enrolled)"], errors="coerce").fillna(0.0)
            s1_app = pd.to_numeric(df["Curricular units 1st sem (approved)"], errors="coerce").fillna(0.0)
            s1_grd = pd.to_numeric(df["Curricular units 1st sem (grade)"], errors="coerce").fillna(0.0)

            s2_enr = pd.to_numeric(df["Curricular units 2nd sem (enrolled)"], errors="coerce").fillna(0.0)
            s2_evl = pd.to_numeric(df["Curricular units 2nd sem (evaluations)"], errors="coerce").fillna(0.0)
            s2_app = pd.to_numeric(df["Curricular units 2nd sem (approved)"], errors="coerce").fillna(0.0)
            s2_grd = pd.to_numeric(df["Curricular units 2nd sem (grade)"], errors="coerce").fillna(0.0)
            s2_wo = pd.to_numeric(df["Curricular units 2nd sem (without evaluations)"], errors="coerce").fillna(0.0)

            df["sem2_approval_rate"] = _safe_divide(s2_app, s2_enr)
            df["sem2_eval_success_rate"] = _safe_divide(s2_app, s2_evl)
            df["sem2_unassessed_ratio"] = _safe_divide(s2_wo, s2_enr)
            df["sem2_failed_units"] = np.maximum(0.0, s2_enr - s2_app)
            df["sem2_grade_zero_flag"] = (s2_grd == 0).astype(float)
            df["grade_progression"] = s2_grd - s1_grd
            df["approved_progression"] = s2_app - s1_app
            df["total_units_approved"] = s1_app + s2_app
            df["total_units_enrolled"] = s1_enr + s2_enr
            df["overall_completion_rate"] = _safe_divide(df["total_units_approved"], df["total_units_enrolled"])

        return df

    def get_feature_names_out(self, input_features=None):
        base = getattr(
            self,
            "base_features_",
            get_features_for_checkpoint(self.checkpoint, include_sensitive=self.include_sensitive),
        )
        eng = getattr(
            self,
            "engineered_features_",
            get_engineered_feature_names(self.checkpoint, enable_engineering=self.enable_engineering),
        )
        if self.enable_engineering and not self.include_sensitive:
            eng = [f for f in eng if f != "non_traditional_age_flag"]
        return np.array(base + eng, dtype=object)
