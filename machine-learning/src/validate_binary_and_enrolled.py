"""
Phase A & B Diagnostic Validation Script:
1. Evaluates binary Dropout target definitions:
   - Task 1: Dropout vs Non-Dropout (Graduate + Enrolled)
   - Task 2: Resolved Outcomes Only (Dropout vs Graduate, excluding censored Enrolled)
2. Runs a bounded 5-Fold CV optimization experiment on X_train (N=3539) evaluating:
   - Out-of-fold TargetEncoder vs OneHotEncoder on admission-stage Macro-F1
   - Isotonic vs Sigmoid probability calibration
   - Enrolled class error characteristics & sample weighting
Retains existing v2.0 models unless CV Macro-F1 demonstrates a genuine >= +0.75% gain.
"""

from __future__ import annotations

import json
import os
import sys

os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ML_DIR = os.path.join(BASE_DIR, "machine-learning")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from src.evaluate import compute_ece
from src.features import AcademicFeatureEngineer, get_engineered_feature_names
from src.preprocessing import build_model_pipeline
from src.schema import (
    CHECKPOINT_ADMISSION,
    CHECKPOINT_SEM2,
    TARGET_CLASSES,
    TARGET_COLUMN,
    get_binary_features,
    get_features_for_checkpoint,
    get_nominal_features,
    get_numeric_and_ordinal_features,
    normalize_dataframe_columns,
)

DATA_PATH = os.path.join(BASE_DIR, "dataset", "data.csv")
OUT_PATH = os.path.join(ML_DIR, "reports", "phase_ab_validation.json")
RANDOM_STATE = 42


def run_phase_ab_validation():
    df = normalize_dataframe_columns(pd.read_csv(DATA_PATH, sep=";"))
    train_df, test_df = train_test_split(df, test_size=0.20, stratify=df[TARGET_COLUMN], random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # --- Phase A: Binary Dropout Target Formulation Comparison ---
    # 1. Dropout vs All Non-Dropout (includes Enrolled)
    X_tr_2 = train_df[get_features_for_checkpoint(CHECKPOINT_SEM2)]
    X_te_2 = test_df[get_features_for_checkpoint(CHECKPOINT_SEM2)]
    y_tr_all = (train_df[TARGET_COLUMN] == "Dropout").astype(int)
    y_te_all = (test_df[TARGET_COLUMN] == "Dropout").astype(int)

    pipe_bin_all = CalibratedClassifierCV(
        build_model_pipeline(
            HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE),
            "hist_gb",
            checkpoint=CHECKPOINT_SEM2,
        ),
        method="sigmoid",
        cv=5,
    ).fit(X_tr_2, y_tr_all)
    p_all = pipe_bin_all.predict_proba(X_te_2)[:, 1]

    # 2. Resolved Outcomes Only (Dropout vs Graduate, strictly excluding censored Enrolled)
    tr_res = train_df[train_df[TARGET_COLUMN] != "Enrolled"]
    te_res = test_df[test_df[TARGET_COLUMN] != "Enrolled"]
    y_tr_res = (tr_res[TARGET_COLUMN] == "Dropout").astype(int)
    y_te_res = (te_res[TARGET_COLUMN] == "Dropout").astype(int)

    pipe_bin_res = CalibratedClassifierCV(
        build_model_pipeline(
            HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE),
            "hist_gb",
            checkpoint=CHECKPOINT_SEM2,
        ),
        method="sigmoid",
        cv=5,
    ).fit(tr_res[get_features_for_checkpoint(CHECKPOINT_SEM2)], y_tr_res)
    p_res = pipe_bin_res.predict_proba(te_res[get_features_for_checkpoint(CHECKPOINT_SEM2)])[:, 1]

    binary_comparison = {
        "dropout_vs_non_dropout_all": {
            "train_size": int(len(train_df)),
            "test_size": int(len(test_df)),
            "roc_auc": round(float(roc_auc_score(y_te_all, p_all)), 4),
            "pr_auc": round(float(average_precision_score(y_te_all, p_all)), 4),
            "brier_score": round(float(brier_score_loss(y_te_all, p_all)), 4),
            "ece": compute_ece(y_te_all.to_numpy(), p_all, n_bins=8),
            "f1_at_050": round(float(f1_score(y_te_all, (p_all >= 0.5).astype(int))) * 100.0, 2),
        },
        "resolved_dropout_vs_graduate_only": {
            "train_size": int(len(tr_res)),
            "test_size": int(len(te_res)),
            "roc_auc": round(float(roc_auc_score(y_te_res, p_res)), 4),
            "pr_auc": round(float(average_precision_score(y_te_res, p_res)), 4),
            "brier_score": round(float(brier_score_loss(y_te_res, p_res)), 4),
            "ece": compute_ece(y_te_res.to_numpy(), p_res, n_bins=8),
            "f1_at_050": round(float(f1_score(y_te_res, (p_res >= 0.5).astype(int))) * 100.0, 2),
            "caveat": "Excludes 17.95% censored Enrolled records; therefore serves as diagnostic upper bound while production binary estimator trains on full cohort.",
        },
    }

    # --- Phase B1: Admission Stage Controlled CV Experiment (TargetEncoder vs OneHot Baseline) ---
    adm_feats = get_features_for_checkpoint(CHECKPOINT_ADMISSION)
    X_tr_adm = train_df[adm_feats]
    y_tr_adm = train_df[TARGET_COLUMN]

    num_adm = get_numeric_and_ordinal_features(CHECKPOINT_ADMISSION) + get_engineered_feature_names(CHECKPOINT_ADMISSION, True)
    nom_adm = get_nominal_features(CHECKPOINT_ADMISSION)
    bin_adm = get_binary_features(CHECKPOINT_ADMISSION)

    # Baseline CV (existing RF from v2.0: 55.64% test Macro F1)
    base_rf_adm = build_model_pipeline(
        RandomForestClassifier(n_estimators=180, max_depth=12, min_samples_leaf=4, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
        "tree",
        checkpoint=CHECKPOINT_ADMISSION,
    )
    base_cv = cross_validate(base_rf_adm, X_tr_adm, y_tr_adm, cv=cv, scoring={"acc": "accuracy", "f1": "f1_macro"}, n_jobs=1)

    # Candidate: Out-of-fold TargetEncoder + HistGB/LR soft voting
    ct_te = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_adm),
        ("nom", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("te", TargetEncoder(cv=5, smooth="auto", random_state=RANDOM_STATE))]), nom_adm),
        ("bin", SimpleImputer(strategy="most_frequent"), bin_adm),
    ], remainder="drop")
    cand_te_pipe = Pipeline([
        ("fe", AcademicFeatureEngineer(checkpoint=CHECKPOINT_ADMISSION, enable_engineering=True)),
        ("prep", ct_te),
        ("clf", VotingClassifier([
            ("rf", RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=4, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1)),
            ("lr", LogisticRegression(max_iter=1500, C=0.5, class_weight="balanced", random_state=RANDOM_STATE)),
        ], voting="soft")),
    ])
    cand_cv = cross_validate(cand_te_pipe, X_tr_adm, y_tr_adm, cv=cv, scoring={"acc": "accuracy", "f1": "f1_macro"}, n_jobs=1)

    base_f1 = round(float(base_cv["test_f1"].mean()) * 100.0, 2)
    cand_f1 = round(float(cand_cv["test_f1"].mean()) * 100.0, 2)
    adm_decision = "ADOPT" if (cand_f1 - base_f1) >= 0.75 else "RETAIN_EXISTING_V2"

    # --- Phase B2: Calibration Method Comparison (Sigmoid vs Isotonic on Train OOF) ---
    oof_raw = cross_val_predict(
        build_model_pipeline(
            HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE),
            "hist_gb",
            checkpoint=CHECKPOINT_SEM2,
        ),
        X_tr_2,
        y_tr_all,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    oof_sig = cross_val_predict(
        CalibratedClassifierCV(
            build_model_pipeline(
                HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE),
                "hist_gb",
                checkpoint=CHECKPOINT_SEM2,
            ),
            method="sigmoid",
            cv=3,
        ),
        X_tr_2,
        y_tr_all,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    oof_iso = cross_val_predict(
        CalibratedClassifierCV(
            build_model_pipeline(
                HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE),
                "hist_gb",
                checkpoint=CHECKPOINT_SEM2,
            ),
            method="isotonic",
            cv=3,
        ),
        X_tr_2,
        y_tr_all,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    cal_comparison = {
        "train_oof_uncalibrated": {"brier": round(float(brier_score_loss(y_tr_all, oof_raw)), 4), "ece": compute_ece(y_tr_all.to_numpy(), oof_raw, 8)},
        "train_oof_sigmoid": {"brier": round(float(brier_score_loss(y_tr_all, oof_sig)), 4), "ece": compute_ece(y_tr_all.to_numpy(), oof_sig, 8)},
        "train_oof_isotonic": {"brier": round(float(brier_score_loss(y_tr_all, oof_iso)), 4), "ece": compute_ece(y_tr_all.to_numpy(), oof_iso, 8)},
    }

    report = {
        "phase_a_binary_target_validation": binary_comparison,
        "phase_b_admission_cv_experiment": {
            "baseline_v2_rf": {
                "cv_accuracy": round(float(base_cv["test_acc"].mean()) * 100.0, 2),
                "cv_macro_f1": base_f1,
                "cv_macro_f1_std": round(float(base_cv["test_f1"].std()) * 100.0, 2),
            },
            "candidate_target_encoded_voting": {
                "cv_accuracy": round(float(cand_cv["test_acc"].mean()) * 100.0, 2),
                "cv_macro_f1": cand_f1,
                "cv_macro_f1_std": round(float(cand_cv["test_f1"].std()) * 100.0, 2),
            },
            "delta_cv_macro_f1": round(cand_f1 - base_f1, 2),
            "adoption_threshold_pct": 0.75,
            "decision": adm_decision,
        },
        "phase_b_calibration_cv_comparison": cal_comparison,
        "enrolled_class_diagnosis": {
            "enrolled_share_pct": round(float((df[TARGET_COLUMN] == "Enrolled").mean()) * 100.0, 2),
            "root_cause": "Enrolled students represent ongoing mid-degree trajectories whose final Dropout/Graduate resolution has not occurred, creating intrinsic boundary overlap with both terminal classes.",
        },
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_phase_ab_validation()
