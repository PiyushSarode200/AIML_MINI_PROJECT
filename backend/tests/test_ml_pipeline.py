"""
Phase A Scientific Validation Tests:
- Zero train/test split contamination
- Checkpoint-strict feature isolation (zero future leakage)
- Division-by-zero resilience in AcademicFeatureEngineer
- Unknown category resilience in fitted ColumnTransformer pipelines
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ML_DIR = os.path.join(BASE_DIR, "machine-learning")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from src.features import AcademicFeatureEngineer  # noqa: E402
from src.schema import (  # noqa: E402
    CHECKPOINT_ADMISSION,
    CHECKPOINT_SEM1,
    CHECKPOINT_SEM2,
    TARGET_COLUMN,
    get_features_for_checkpoint,
    normalize_dataframe_columns,
)
from backend.services.registry_service import registry_service  # noqa: E402


def test_train_test_split_disjoint_and_stratified():
    df = normalize_dataframe_columns(pd.read_csv(os.path.join(BASE_DIR, "dataset", "data.csv"), sep=";"))
    train_df, test_df = train_test_split(df, test_size=0.20, stratify=df[TARGET_COLUMN], random_state=42)
    assert len(train_df) == 3539
    assert len(test_df) == 885
    assert set(train_df.index).isdisjoint(set(test_df.index))
    train_ratio = (train_df[TARGET_COLUMN] == "Dropout").mean()
    test_ratio = (test_df[TARGET_COLUMN] == "Dropout").mean()
    assert abs(train_ratio - test_ratio) < 0.005


def test_admission_feature_engineer_blocks_future_semester_columns():
    df = normalize_dataframe_columns(pd.read_csv(os.path.join(BASE_DIR, "dataset", "data.csv"), sep=";")).head(10)
    fe = AcademicFeatureEngineer(checkpoint=CHECKPOINT_ADMISSION, enable_engineering=True)
    fe.fit(df)
    transformed = fe.transform(df)
    for col in transformed.columns:
        assert "1st sem" not in col and "2nd sem" not in col
        assert "sem1" not in col and "sem2" not in col
    assert len(fe.base_features_) == 24


def test_sem1_feature_engineer_blocks_sem2_columns():
    df = normalize_dataframe_columns(pd.read_csv(os.path.join(BASE_DIR, "dataset", "data.csv"), sep=";")).head(10)
    fe = AcademicFeatureEngineer(checkpoint=CHECKPOINT_SEM1, enable_engineering=True)
    fe.fit(df)
    transformed = fe.transform(df)
    for col in transformed.columns:
        assert "2nd sem" not in col and "sem2" not in col
    assert len(fe.base_features_) == 30


def test_feature_engineer_division_by_zero_is_finite():
    zero_row = {col: 0.0 for col in get_features_for_checkpoint(CHECKPOINT_SEM2)}
    zero_row["Admission grade"] = 120.0
    zero_row["Previous qualification (grade)"] = 110.0
    zero_row["Age at enrollment"] = 20
    df = pd.DataFrame([zero_row])
    fe = AcademicFeatureEngineer(checkpoint=CHECKPOINT_SEM2, enable_engineering=True)
    fe.fit(df)
    out = fe.transform(df)
    assert not out.isna().any().any()
    assert np.isfinite(out.to_numpy(dtype=float)).all()
    assert float(out["sem1_approval_rate"].iloc[0]) == 0.0
    assert float(out["overall_completion_rate"].iloc[0]) == 0.0


def test_pipelines_handle_unseen_categorical_codes_gracefully():
    pipe_lr = registry_service.load_verified_pipeline(CHECKPOINT_SEM2, "logistic_regression")
    pipe_hgb = registry_service.load_verified_pipeline(CHECKPOINT_SEM2, "hist_gradient_boosting")
    features = get_features_for_checkpoint(CHECKPOINT_SEM2)
    row = {col: 1 for col in features}
    row["Course"] = 999999  # Unseen category code
    row["Nacionality"] = 88888
    row["Admission grade"] = 130.0
    X = pd.DataFrame([row], columns=features)
    p1 = pipe_lr.predict_proba(X)
    p2 = pipe_hgb.predict_proba(X)
    assert p1.shape == (1, 3) and np.isclose(p1.sum(), 1.0)
    assert p2.shape == (1, 3) and np.isclose(p2.sum(), 1.0)
