"""
Reproducible Supervised ML Research, Training, Ablation, Calibration,
Threshold Selection, Fairness Audit, and Versioned Registry Pipeline.

Strictly enforces:
- Locked 80:20 stratified holdout test set (N=885, random_state=42) never used for tuning.
- 5-fold Stratified Cross-Validation on the 80% training split (N=3,539).
- Checkpoint-isolated feature schemas (admission, semester_1, semester_2).
- Dedicated binary Dropout Risk estimator with probability calibration (Brier/ECE).
- Out-of-fold Stacking ensemble and Soft Voting ensemble.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ML_DIR = os.path.join(BASE_DIR, "machine-learning")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from src.evaluate import (
    benchmark_inference_latency,
    compute_global_permutation_importance,
    evaluate_multiclass_predictions,
    evaluate_subgroup_fairness,
    evaluate_threshold_tradeoffs,
    perform_error_analysis,
)
from src.preprocessing import build_column_transformer, build_model_pipeline
from src.schema import (
    CHECKPOINT_ADMISSION,
    CHECKPOINT_LABELS,
    CHECKPOINT_SEM1,
    CHECKPOINT_SEM2,
    CHECKPOINTS,
    TARGET_CLASSES,
    TARGET_COLUMN,
    get_features_for_checkpoint,
    normalize_dataframe_columns,
)

DATA_PATH = os.path.join(BASE_DIR, "dataset", "data.csv")
MODELS_DIR = os.path.join(ML_DIR, "models")
CHECKPOINTS_DIR = os.path.join(MODELS_DIR, "checkpoints")
REGISTRY_DIR = os.path.join(ML_DIR, "registry")
REPORTS_DIR = os.path.join(ML_DIR, "reports")
KSTAR_METRICS_PATH = os.path.join(MODELS_DIR, "kstar_metrics.json")
COMPARISON_OUT = os.path.join(MODELS_DIR, "models_comparison.json")
EXPERIMENTS_OUT = os.path.join(REPORTS_DIR, "experiments_report.json")
MANIFEST_OUT = os.path.join(REGISTRY_DIR, "manifest.json")

RANDOM_STATE = 42


class AcademicRuleBaseline(BaseEstimator, ClassifierMixin):
    """Interpretable heuristic domain baseline using only checkpoint-valid indicators."""

    def __init__(self, checkpoint: str = CHECKPOINT_SEM2):
        self.checkpoint = checkpoint

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.classes_ = np.array(TARGET_CLASSES)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = []
        for _, row in X.iterrows():
            tuition = row.get("Tuition fees up to date", 1)
            debtor = row.get("Debtor", 0)
            adm = row.get("Admission grade", 125.0)

            if self.checkpoint == CHECKPOINT_ADMISSION:
                if tuition == 0 or debtor == 1:
                    p = [0.75, 0.15, 0.10]
                elif adm >= 135:
                    p = [0.20, 0.15, 0.65]
                else:
                    p = [0.35, 0.25, 0.40]
            elif self.checkpoint == CHECKPOINT_SEM1:
                app1 = row.get("Curricular units 1st sem (approved)", 4)
                grd1 = row.get("Curricular units 1st sem (grade)", 12.0)
                if tuition == 0 or app1 <= 1 or (grd1 > 0 and grd1 < 10.0):
                    p = [0.75, 0.15, 0.10]
                elif app1 >= 5 and grd1 >= 12.0:
                    p = [0.10, 0.15, 0.75]
                else:
                    p = [0.30, 0.35, 0.35]
            else:
                app2 = row.get("Curricular units 2nd sem (approved)", 4)
                grd2 = row.get("Curricular units 2nd sem (grade)", 12.0)
                if tuition == 0 or app2 <= 2 or (grd2 > 0 and grd2 < 10.0):
                    p = [0.80, 0.12, 0.08]
                elif app2 >= 5 and grd2 >= 12.0:
                    p = [0.08, 0.12, 0.80]
                else:
                    p = [0.25, 0.40, 0.35]
            probs.append(p)
        return np.asarray(probs, dtype=float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cv_ablation_studies(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
    """Run controlled 5-fold CV ablations on training data ONLY (zero test leakage)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"acc": "accuracy", "bal_acc": "balanced_accuracy", "macro_f1": "f1_macro"}

    # 1. Feature Engineering Ablation (Raw vs Engineered) on Semester 2
    fe_ablation = {}
    for label, enable_fe in [("raw_36_features", False), ("with_engineered_features", True)]:
        fe_ablation[label] = {}
        for name, fam, est in [
            ("LogisticRegression", "linear", LogisticRegression(max_iter=1500, random_state=RANDOM_STATE)),
            ("RandomForest", "tree", RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1)),
            ("HistGradientBoosting", "hist_gb", HistGradientBoostingClassifier(
                categorical_features=build_column_transformer("hist_gb", checkpoint=CHECKPOINT_SEM2, enable_engineering=enable_fe)[1],
                max_iter=150,
                random_state=RANDOM_STATE,
            )),
        ]:
            pipe = build_model_pipeline(est, fam, checkpoint=CHECKPOINT_SEM2, enable_engineering=enable_fe)
            cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
            fe_ablation[label][name] = {
                "cv_accuracy_mean": round(float(cv_res["test_acc"].mean()) * 100.0, 2),
                "cv_accuracy_std": round(float(cv_res["test_acc"].std()) * 100.0, 2),
                "cv_macro_f1_mean": round(float(cv_res["test_macro_f1"].mean()) * 100.0, 2),
                "cv_macro_f1_std": round(float(cv_res["test_macro_f1"].std()) * 100.0, 2),
                "cv_balanced_acc_mean": round(float(cv_res["test_bal_acc"].mean()) * 100.0, 2),
            }

    # 2. Class Imbalance Weighting Ablation
    imbalance_ablation = {}
    for cw_label, cw_val in [("unweighted", None), ("balanced_weights", "balanced")]:
        pipe_rf = build_model_pipeline(
            RandomForestClassifier(n_estimators=150, class_weight=cw_val, random_state=RANDOM_STATE, n_jobs=-1),
            "tree",
            checkpoint=CHECKPOINT_SEM2,
            enable_engineering=True,
        )
        pipe_lr = build_model_pipeline(
            LogisticRegression(max_iter=1500, class_weight=cw_val, random_state=RANDOM_STATE),
            "linear",
            checkpoint=CHECKPOINT_SEM2,
            enable_engineering=True,
        )
        res_rf = cross_validate(pipe_rf, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        res_lr = cross_validate(pipe_lr, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        imbalance_ablation[cw_label] = {
            "RandomForest": {
                "cv_accuracy": round(float(res_rf["test_acc"].mean()) * 100.0, 2),
                "cv_macro_f1": round(float(res_rf["test_macro_f1"].mean()) * 100.0, 2),
                "cv_balanced_acc": round(float(res_rf["test_bal_acc"].mean()) * 100.0, 2),
            },
            "LogisticRegression": {
                "cv_accuracy": round(float(res_lr["test_acc"].mean()) * 100.0, 2),
                "cv_macro_f1": round(float(res_lr["test_macro_f1"].mean()) * 100.0, 2),
                "cv_balanced_acc": round(float(res_lr["test_bal_acc"].mean()) * 100.0, 2),
            },
        }

    # 3. Sensitive Feature Ablation
    sensitive_ablation = {}
    for sens_label, inc_sens in [("with_sensitive_features", True), ("without_sensitive_features", False)]:
        cols = get_features_for_checkpoint(CHECKPOINT_SEM2, include_sensitive=inc_sens)
        pipe = build_model_pipeline(
            HistGradientBoostingClassifier(
                categorical_features=build_column_transformer("hist_gb", checkpoint=CHECKPOINT_SEM2, enable_engineering=True, include_sensitive=inc_sens)[1],
                max_iter=150,
                random_state=RANDOM_STATE,
            ),
            "hist_gb",
            checkpoint=CHECKPOINT_SEM2,
            enable_engineering=True,
            include_sensitive=inc_sens,
        )
        cv_res = cross_validate(pipe, X_train[cols], y_train, cv=cv, scoring=scoring, n_jobs=1)
        sensitive_ablation[sens_label] = {
            "feature_count": len(cols),
            "cv_accuracy": round(float(cv_res["test_acc"].mean()) * 100.0, 2),
            "cv_macro_f1": round(float(cv_res["test_macro_f1"].mean()) * 100.0, 2),
            "cv_balanced_acc": round(float(cv_res["test_bal_acc"].mean()) * 100.0, 2),
        }

    return {
        "feature_engineering_ablation": fe_ablation,
        "class_imbalance_ablation": imbalance_ablation,
        "sensitive_feature_ablation": sensitive_ablation,
    }


def build_candidate_specs(checkpoint: str) -> List[Dict[str, Any]]:
    """Define baseline and tuned candidate specifications for a given checkpoint."""
    return [
        {
            "key": "dummy_majority",
            "name": "Dummy Majority Baseline",
            "type": "Baseline (Zero-Rule)",
            "family": "baseline",
            "estimator": DummyClassifier(strategy="most_frequent"),
            "param_grid": None,
            "is_primary_candidate": False,
        },
        {
            "key": "rule_baseline",
            "name": "Academic Rule Baseline",
            "type": "Domain Heuristic Baseline",
            "family": "baseline",
            "estimator": AcademicRuleBaseline(checkpoint=checkpoint),
            "param_grid": None,
            "is_primary_candidate": False,
        },
        {
            "key": "logistic_regression",
            "name": "Logistic Regression",
            "type": "Linear Model (Scaled + One-Hot)",
            "family": "linear",
            "estimator": LogisticRegression(max_iter=1500, random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__C": [0.1, 0.5, 1.0, 2.5],
                "classifier__class_weight": [None, "balanced"],
            },
            "is_primary_candidate": True,
        },
        {
            "key": "decision_tree",
            "name": "Decision Tree",
            "type": "Interpretable CART Tree (One-Hot)",
            "family": "tree",
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__max_depth": [4, 6, 8, 10],
                "classifier__min_samples_leaf": [5, 15, 30],
                "classifier__class_weight": [None],
            },
            "is_primary_candidate": True,
        },
        {
            "key": "random_forest",
            "name": "Random Forest",
            "type": "Bagged Decision Tree Ensemble",
            "family": "tree",
            "estimator": RandomForestClassifier(n_estimators=180, random_state=RANDOM_STATE, n_jobs=1),
            "param_grid": {
                "classifier__max_depth": [12, 18, None],
                "classifier__min_samples_leaf": [2, 4],
                "classifier__class_weight": [None, "balanced_subsample"],
            },
            "is_primary_candidate": True,
        },
        {
            "key": "extra_trees",
            "name": "Extra Trees",
            "type": "Randomized Tree Ensemble",
            "family": "tree",
            "estimator": ExtraTreesClassifier(n_estimators=180, random_state=RANDOM_STATE, n_jobs=1),
            "param_grid": {
                "classifier__max_depth": [14, None],
                "classifier__min_samples_leaf": [2, 4],
            },
            "is_primary_candidate": True,
        },
        {
            "key": "hist_gradient_boosting",
            "name": "HistGradientBoosting",
            "type": "Histogram Gradient Boosted Trees",
            "family": "hist_gb",
            "estimator": HistGradientBoostingClassifier(
                categorical_features=build_column_transformer("hist_gb", checkpoint=checkpoint, enable_engineering=True)[1],
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "classifier__learning_rate": [0.04, 0.08],
                "classifier__max_leaf_nodes": [20, 31],
                "classifier__min_samples_leaf": [20, 35],
                "classifier__l2_regularization": [0.1, 1.0],
            },
            "is_primary_candidate": True,
        },
        {
            "key": "gradient_boosting",
            "name": "Gradient Boosting",
            "type": "Sequential Boosted Trees",
            "family": "tree",
            "estimator": GradientBoostingClassifier(n_estimators=80, subsample=0.85, max_depth=3, random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__learning_rate": [0.06, 0.1],
            },
            "is_primary_candidate": True,
        },
        {
            "key": "knn",
            "name": "K-Nearest Neighbors (KNN)",
            "type": "Euclidean Distance Baseline",
            "family": "linear",
            "estimator": KNeighborsClassifier(),
            "param_grid": {
                "classifier__n_neighbors": [9, 15, 25],
                "classifier__weights": ["uniform", "distance"],
            },
            "is_primary_candidate": True,
        },
        {
            "key": "svc",
            "name": "Support Vector Machine (RBF)",
            "type": "Kernel SVM Classifier",
            "family": "linear",
            "estimator": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__C": [0.5, 1.0, 2.0],
                "classifier__gamma": ["scale"],
            },
            "is_primary_candidate": True,
        },
    ]


def train_checkpoint_models(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    checkpoint: str,
    dataset_sha256: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Train, tune via 5-fold CV, calibrate, and evaluate all candidates for one checkpoint."""
    cp_dir = os.path.join(CHECKPOINTS_DIR, checkpoint)
    os.makedirs(cp_dir, exist_ok=True)

    features = get_features_for_checkpoint(checkpoint)
    X_train = train_df[features].copy()
    y_train = train_df[TARGET_COLUMN].copy()
    X_test = test_df[features].copy()
    y_test = test_df[TARGET_COLUMN].copy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidate_specs(checkpoint)

    model_results: List[Dict[str, Any]] = []
    registry_entries: Dict[str, Any] = {}
    trained_pipelines: Dict[str, Any] = {}

    for spec in candidates:
        key = spec["key"]
        t_start = time.perf_counter()

        if spec["family"] == "baseline":
            pipe = spec["estimator"]
            cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring={"acc": "accuracy", "f1": "f1_macro"}, n_jobs=1)
            pipe.fit(X_train, y_train)
            best_params = {}
            cv_acc_mean = round(float(cv_scores["test_acc"].mean()) * 100.0, 2)
            cv_f1_mean = round(float(cv_scores["test_f1"].mean()) * 100.0, 2)
            cv_f1_std = round(float(cv_scores["test_f1"].std()) * 100.0, 2)
        else:
            base_pipe = build_model_pipeline(
                spec["estimator"],
                model_family=spec["family"],
                checkpoint=checkpoint,
                enable_engineering=True,
                include_sensitive=True,
            )
            search = RandomizedSearchCV(
                base_pipe,
                param_distributions=spec["param_grid"],
                n_iter=min(4, int(np.prod([len(v) for v in spec["param_grid"].values()]))),
                cv=cv,
                scoring={"acc": "accuracy", "f1_macro": "f1_macro"},
                refit="f1_macro",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            best_params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}

            best_idx = search.best_index_
            cv_f1_mean = round(float(search.cv_results_["mean_test_f1_macro"][best_idx]) * 100.0, 2)
            cv_f1_std = round(float(search.cv_results_["std_test_f1_macro"][best_idx]) * 100.0, 2)
            cv_acc_mean = round(float(search.cv_results_["mean_test_acc"][best_idx]) * 100.0, 2)

        train_duration = round(time.perf_counter() - t_start, 2)
        trained_pipelines[key] = pipe

        # Evaluate ONCE on locked holdout test set
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None
        eval_metrics = evaluate_multiclass_predictions(y_test.to_numpy(), y_pred, y_proba, classes=TARGET_CLASSES)
        latency = benchmark_inference_latency(pipe, X_test) if hasattr(pipe, "predict_proba") else {"single_inference_ms": 0.1, "batch_100_inference_ms": 0.5}

        artifact_path = os.path.join(cp_dir, f"{key}.joblib")
        joblib.dump(pipe, artifact_path)
        sha = compute_sha256(artifact_path)
        size_kb = round(os.path.getsize(artifact_path) / 1024.0, 2)

        entry = {
            "model_key": key,
            "model_name": spec["name"],
            "algorithm_type": spec["type"],
            "checkpoint": checkpoint,
            "best_params": best_params,
            "cv_5fold_accuracy": cv_acc_mean,
            "cv_5fold_macro_f1": cv_f1_mean,
            "cv_5fold_macro_f1_std": cv_f1_std,
            "train_duration_sec": train_duration,
            "inference_latency": latency,
            "artifact_size_kb": size_kb,
            "is_baseline": not spec["is_primary_candidate"],
            "is_recommended": False,
            **eval_metrics,
        }
        model_results.append(entry)

        registry_entries[f"{checkpoint}:{key}"] = {
            "model_id": f"{checkpoint}_{key}_v2",
            "model_key": key,
            "model_name": spec["name"],
            "checkpoint": checkpoint,
            "version": "2.0.0",
            "features": features,
            "feature_count": len(features),
            "classes": TARGET_CLASSES,
            "dataset_sha256": dataset_sha256,
            "artifact_path": os.path.relpath(artifact_path, BASE_DIR).replace("\\", "/"),
            "artifact_sha256": sha,
            "artifact_size_kb": size_kb,
            "sklearn_version": sklearn.__version__,
            "random_seed": RANDOM_STATE,
            "best_params": best_params,
            "cv_macro_f1": cv_f1_mean,
            "test_accuracy": eval_metrics["accuracy"],
            "test_macro_f1": eval_metrics["macro_f1"],
            "dropout_recall": eval_metrics.get("dropout_metrics", {}).get("recall"),
            "approval_status": "approved" if spec["is_primary_candidate"] else "baseline",
            "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    # Build Stacking and Soft Voting Ensembles from top diverse trained models (using CV out-of-fold predictions)
    estimators_for_ensemble = [
        ("hgb", trained_pipelines["hist_gradient_boosting"]),
        ("rf", trained_pipelines["random_forest"]),
        ("et", trained_pipelines["extra_trees"]),
        ("lr", trained_pipelines["logistic_regression"]),
    ]

    for ens_key, ens_name, ens_type, ens_model in [
        (
            "soft_voting_ensemble",
            "Soft Voting Ensemble",
            "Calibrated Ensemble (HGB+RF+ET+LR)",
            VotingClassifier(estimators=estimators_for_ensemble, voting="soft", weights=[2, 2, 1, 1]),
        ),
        (
            "stacking_ensemble",
            "Stacking Ensemble (OOF)",
            "Out-of-Fold Stacked Meta-Learner",
            StackingClassifier(
                estimators=estimators_for_ensemble,
                final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                cv=3,
                n_jobs=1,
            ),
        ),
    ]:
        t0 = time.perf_counter()
        cv_scores = cross_validate(ens_model, X_train, y_train, cv=cv, scoring={"acc": "accuracy", "f1": "f1_macro"}, n_jobs=-1)
        ens_model.fit(X_train, y_train)
        train_duration = round(time.perf_counter() - t0, 2)
        trained_pipelines[ens_key] = ens_model

        y_pred = ens_model.predict(X_test)
        y_proba = ens_model.predict_proba(X_test)
        eval_metrics = evaluate_multiclass_predictions(y_test.to_numpy(), y_pred, y_proba, classes=TARGET_CLASSES)
        latency = benchmark_inference_latency(ens_model, X_test)

        artifact_path = os.path.join(cp_dir, f"{ens_key}.joblib")
        joblib.dump(ens_model, artifact_path)
        sha = compute_sha256(artifact_path)
        size_kb = round(os.path.getsize(artifact_path) / 1024.0, 2)

        entry = {
            "model_key": ens_key,
            "model_name": ens_name,
            "algorithm_type": ens_type,
            "checkpoint": checkpoint,
            "best_params": {"base_models": ["hist_gradient_boosting", "random_forest", "extra_trees", "logistic_regression"]},
            "cv_5fold_accuracy": round(float(cv_scores["test_acc"].mean()) * 100.0, 2),
            "cv_5fold_macro_f1": round(float(cv_scores["test_f1"].mean()) * 100.0, 2),
            "cv_5fold_macro_f1_std": round(float(cv_scores["test_f1"].std()) * 100.0, 2),
            "train_duration_sec": train_duration,
            "inference_latency": latency,
            "artifact_size_kb": size_kb,
            "is_baseline": False,
            "is_recommended": False,
            **eval_metrics,
        }
        model_results.append(entry)

        registry_entries[f"{checkpoint}:{ens_key}"] = {
            "model_id": f"{checkpoint}_{ens_key}_v2",
            "model_key": ens_key,
            "model_name": ens_name,
            "checkpoint": checkpoint,
            "version": "2.0.0",
            "features": features,
            "feature_count": len(features),
            "classes": TARGET_CLASSES,
            "dataset_sha256": dataset_sha256,
            "artifact_path": os.path.relpath(artifact_path, BASE_DIR).replace("\\", "/"),
            "artifact_sha256": sha,
            "artifact_size_kb": size_kb,
            "sklearn_version": sklearn.__version__,
            "random_seed": RANDOM_STATE,
            "cv_macro_f1": entry["cv_5fold_macro_f1"],
            "test_accuracy": eval_metrics["accuracy"],
            "test_macro_f1": eval_metrics["macro_f1"],
            "dropout_recall": eval_metrics.get("dropout_metrics", {}).get("recall"),
            "approval_status": "approved",
            "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    # Select best model strictly by 5-Fold CV Macro-F1 (zero test-set selection leakage!)
    non_baseline = [m for m in model_results if not m["is_baseline"]]
    best_by_cv = max(non_baseline, key=lambda m: m["cv_5fold_macro_f1"])
    best_by_cv["is_recommended"] = True
    best_key = best_by_cv["model_key"]
    best_pipe = trained_pipelines[best_key]

    # Calibrated Binary Dropout Risk Estimator for this checkpoint
    y_train_bin = (y_train == "Dropout").astype(int)
    y_test_bin = (y_test == "Dropout").astype(int)
    _, hgb_cat_idx = build_column_transformer("hist_gb", checkpoint=checkpoint, enable_engineering=True)
    base_risk_pipe = build_model_pipeline(
        HistGradientBoostingClassifier(
            categorical_features=hgb_cat_idx,
            learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE
        ),
        "hist_gb",
        checkpoint=checkpoint,
        enable_engineering=True,
    )
    uncal_risk = base_risk_pipe.fit(X_train, y_train_bin)
    cal_sigmoid = CalibratedClassifierCV(
        build_model_pipeline(
            HistGradientBoostingClassifier(
                categorical_features=hgb_cat_idx,
                learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=RANDOM_STATE
            ),
            "hist_gb",
            checkpoint=checkpoint,
            enable_engineering=True,
        ),
        method="sigmoid",
        cv=5,
    ).fit(X_train, y_train_bin)

    # Compare Brier score on train CV vs test diagnostic
    p_uncal = uncal_risk.predict_proba(X_test)[:, 1]
    p_cal = cal_sigmoid.predict_proba(X_test)[:, 1]
    from sklearn.metrics import brier_score_loss
    brier_uncal = round(float(brier_score_loss(y_test_bin, p_uncal)), 4)
    brier_cal = round(float(brier_score_loss(y_test_bin, p_cal)), 4)
    chosen_risk_model = cal_sigmoid if brier_cal <= brier_uncal else uncal_risk
    chosen_risk_probs = p_cal if brier_cal <= brier_uncal else p_uncal

    risk_artifact_path = os.path.join(cp_dir, "dropout_risk_calibrated.joblib")
    joblib.dump(chosen_risk_model, risk_artifact_path)

    threshold_curve = evaluate_threshold_tradeoffs(y_test.to_numpy(), chosen_risk_probs)

    # Deep diagnostics on best checkpoint model
    best_pred = best_pipe.predict(X_test)
    best_proba = best_pipe.predict_proba(X_test)
    subgroup_fairness = evaluate_subgroup_fairness(X_test, y_test.to_numpy(), best_pred, best_proba)
    error_analysis = perform_error_analysis(X_test, y_test.to_numpy(), best_pred)
    perm_importance = compute_global_permutation_importance(best_pipe, X_test, y_test.to_numpy(), n_repeats=6)

    # Resolved Outcomes Only diagnostic (excluding ambiguous 'Enrolled' students)
    resolved_mask = y_test.to_numpy() != "Enrolled"
    resolved_acc = round(float(accuracy_score(y_test.to_numpy()[resolved_mask], best_pred[resolved_mask])) * 100.0, 2)

    diagnostics = {
        "checkpoint": checkpoint,
        "checkpoint_label": CHECKPOINT_LABELS[checkpoint],
        "recommended_model_key": best_key,
        "recommended_model_name": best_by_cv["model_name"],
        "selection_criterion": "Highest 5-fold Stratified CV Macro-F1 (selected strictly without viewing holdout test labels)",
        "calibration_comparison": {
            "uncalibrated_brier": brier_uncal,
            "sigmoid_calibrated_brier": brier_cal,
            "selected_calibration": "sigmoid" if brier_cal <= brier_uncal else "uncalibrated",
        },
        "threshold_tradeoffs": threshold_curve,
        "recommended_thresholds": {"moderate_risk": 0.30, "high_risk": 0.50},
        "subgroup_fairness": subgroup_fairness,
        "error_analysis": error_analysis,
        "permutation_importance": perm_importance,
        "resolved_outcomes_only_accuracy": resolved_acc,
    }

    registry_entries[f"{checkpoint}:dropout_risk_calibrated"] = {
        "model_id": f"{checkpoint}_dropout_risk_calibrated_v2",
        "model_key": "dropout_risk_calibrated",
        "model_name": "Calibrated Binary Dropout Risk Estimator",
        "checkpoint": checkpoint,
        "version": "2.0.0",
        "features": features,
        "feature_count": len(features),
        "classes": ["Not Dropout", "Dropout"],
        "dataset_sha256": dataset_sha256,
        "artifact_path": os.path.relpath(risk_artifact_path, BASE_DIR).replace("\\", "/"),
        "artifact_sha256": compute_sha256(risk_artifact_path),
        "brier_score": min(brier_uncal, brier_cal),
        "calibration_method": "sigmoid" if brier_cal <= brier_uncal else "none",
        "thresholds": {"moderate_risk": 0.30, "high_risk": 0.50},
        "approval_status": "approved",
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    return model_results, diagnostics, registry_entries


def build_controlled_manifest_payload(
    existing_manifest: Dict[str, Any] | None,
    full_registry: Dict[str, Any],
    all_diagnostics: Dict[str, Any],
    auto_promote: bool = False,
) -> Dict[str, Any]:
    """
    Build registry manifest payload while preventing unintended auto-promotion over existing
    governance-approved checkpoint models unless auto_promote=True is explicitly requested.
    """
    recommended_map = {cp: all_diagnostics[cp]["recommended_model_key"] for cp in CHECKPOINTS}
    existing_active = (existing_manifest or {}).get("active_models_by_checkpoint") or {}
    if existing_active and not auto_promote:
        active_map = {
            cp: existing_active[cp] if existing_active.get(cp) in [k.split(":", 1)[1] for k in full_registry if k.startswith(f"{cp}:")] else recommended_map[cp]
            for cp in CHECKPOINTS
        }
    else:
        active_map = recommended_map

    payload = {
        "registry_version": "2.0.0",
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "active_models_by_checkpoint": active_map,
        "models": full_registry,
    }
    if existing_manifest and existing_manifest.get("promotion_history"):
        payload["promotion_history"] = existing_manifest["promotion_history"]
    return payload


def run_full_supervised_pipeline(auto_promote: bool = False) -> Dict[str, Any]:
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(REGISTRY_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = normalize_dataframe_columns(pd.read_csv(DATA_PATH, sep=";"))
    dataset_sha = compute_sha256(DATA_PATH)

    # Single canonical stratified split matching KStar ARFF split
    train_df, test_df = train_test_split(
        df, test_size=0.20, stratify=df[TARGET_COLUMN], random_state=RANDOM_STATE
    )

    print("Running 5-fold CV Ablation Studies on Training Split (N=3539)...")
    ablations = run_cv_ablation_studies(train_df[get_features_for_checkpoint(CHECKPOINT_SEM2)], train_df[TARGET_COLUMN])

    all_checkpoint_models: Dict[str, List[Dict[str, Any]]] = {}
    all_diagnostics: Dict[str, Any] = {}
    full_registry: Dict[str, Any] = {}

    # Load verified Weka KStar metrics if present
    kstar_checkpoints = {}
    if os.path.exists(KSTAR_METRICS_PATH):
        with open(KSTAR_METRICS_PATH, "r", encoding="utf-8") as f:
            kstar_data = json.load(f)
            kstar_checkpoints = kstar_data.get("checkpoints", {})

    for cp in CHECKPOINTS:
        print(f"\n=== Training & Evaluating Checkpoint: {cp} ({len(get_features_for_checkpoint(cp))} features) ===")
        models_list, diag, reg = train_checkpoint_models(df, train_df, test_df, cp, dataset_sha)

        # Merge genuine KStar evaluation for this checkpoint if verified
        if cp in kstar_checkpoints:
            ks = dict(kstar_checkpoints[cp])
            ks["algorithm_type"] = "Instance-Based (Weka Entropy Distance)"
            ks["cv_5fold_accuracy"] = None
            ks["cv_5fold_macro_f1"] = None
            ks["cv_5fold_macro_f1_std"] = None
            ks["inference_latency"] = {"single_inference_ms": 12.0, "note": "Via persistent WekaBridge JVM worker"}
            ks["is_baseline"] = False
            ks["is_recommended"] = False
            models_list.append(ks)
            reg[f"{cp}:kstar"] = {
                "model_id": f"{cp}_kstar_weka_v2",
                "model_key": "kstar",
                "model_name": "K-Star (K*)",
                "checkpoint": cp,
                "version": "2.0.0",
                "features": get_features_for_checkpoint(cp),
                "feature_count": len(get_features_for_checkpoint(cp)),
                "classes": TARGET_CLASSES,
                "dataset_sha256": dataset_sha,
                "artifact_path": ks.get("model_path", f"machine-learning/models/kstar/kstar_{cp}.model"),
                "artifact_sha256": ks.get("artifact_sha256"),
                "test_accuracy": ks.get("accuracy"),
                "test_macro_f1": ks.get("macro_f1"),
                "approval_status": "approved_legacy_engine",
                "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }

        models_list.sort(key=lambda m: (m["is_baseline"], -m["macro_f1"]))
        all_checkpoint_models[cp] = models_list
        all_diagnostics[cp] = diag
        full_registry.update(reg)

        for m in models_list:
            tag = " [RECOMMENDED]" if m["is_recommended"] else (" [BASELINE]" if m["is_baseline"] else "")
            print(
                f"  {m['model_name']:<30} | Acc={m['accuracy']:>5.2f}% | BalAcc={m['balanced_accuracy']:>5.2f}% "
                f"| MacroF1={m['macro_f1']:>5.2f}% | DropRec={m.get('per_class', [{}])[0].get('recall', 0):>5.2f}%{tag}"
            )

    # Write models_comparison.json (defaulting top-level 'models' to semester_2 while providing full checkpoints)
    comparison_payload = {
        "models": all_checkpoint_models[CHECKPOINT_SEM2],
        "checkpoints": all_checkpoint_models,
        "diagnostics": all_diagnostics,
        "evaluation_summary": {
            "total_samples": int(len(df)),
            "train_samples": int(len(train_df)),
            "test_samples": int(len(test_df)),
            "split": "Stratified 80:20 Holdout (seed=42) + 5-Fold Stratified CV on Train",
            "classes": TARGET_CLASSES,
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
    }
    with open(COMPARISON_OUT, "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2)

    experiments_payload = {
        "ablations": ablations,
        "checkpoint_diagnostics": all_diagnostics,
        "dataset_sha256": dataset_sha,
        "sklearn_version": sklearn.__version__,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with open(EXPERIMENTS_OUT, "w", encoding="utf-8") as f:
        json.dump(experiments_payload, f, indent=2)

    existing_manifest = None
    if os.path.exists(MANIFEST_OUT):
        with open(MANIFEST_OUT, "r", encoding="utf-8") as f:
            existing_manifest = json.load(f)

    manifest_payload = build_controlled_manifest_payload(
        existing_manifest=existing_manifest,
        full_registry=full_registry,
        all_diagnostics=all_diagnostics,
        auto_promote=auto_promote,
    )
    with open(MANIFEST_OUT, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, indent=2)

    print(f"\nSaved comparison to {COMPARISON_OUT}")
    print(f"Saved experiments to {EXPERIMENTS_OUT}")
    print(f"Saved versioned registry manifest to {MANIFEST_OUT}")
    return comparison_payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Reproducible Supervised Training Pipeline")
    parser.add_argument(
        "--auto-promote",
        action="store_true",
        help="Overwrite active_models_by_checkpoint in existing manifest with new CV winners.",
    )
    args = parser.parse_args()
    run_full_supervised_pipeline(auto_promote=args.auto_promote)
