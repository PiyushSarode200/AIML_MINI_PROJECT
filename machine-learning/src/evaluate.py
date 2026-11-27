"""
Centralized Model Evaluation, Calibration, Threshold Optimization, Error Analysis,
Subgroup Fairness Audit, and Global Permutation Importance Framework.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize

from src.schema import TARGET_CLASSES


def compute_ece(y_true_bin: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) on binary probabilities."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_bin)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true_bin[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return round(float(ece), 5)


def evaluate_multiclass_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    classes: List[str] = TARGET_CLASSES,
) -> Dict[str, Any]:
    """Compute comprehensive multiclass and Dropout-focused evaluation metrics."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=classes, zero_division=0
    )

    macro_prec = float(np.mean(prec))
    macro_rec = float(np.mean(rec))
    macro_f1 = float(np.mean(f1))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=classes, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=classes)

    per_class = []
    for idx, cls in enumerate(classes):
        cls_entry: Dict[str, Any] = {
            "class_name": cls,
            "precision": round(float(prec[idx]) * 100.0, 2),
            "recall": round(float(rec[idx]) * 100.0, 2),
            "f1_score": round(float(f1[idx]) * 100.0, 2),
            "support": int(sup[idx]),
        }
        if y_proba is not None and y_proba.shape[1] == len(classes):
            y_bin = (y_true_arr == cls).astype(int)
            p_cls = y_proba[:, idx]
            try:
                cls_entry["roc_auc"] = round(float(roc_auc_score(y_bin, p_cls)), 4)
            except Exception:
                cls_entry["roc_auc"] = None
            try:
                cls_entry["pr_auc"] = round(float(average_precision_score(y_bin, p_cls)), 4)
            except Exception:
                cls_entry["pr_auc"] = None
            try:
                cls_entry["brier_score"] = round(float(brier_score_loss(y_bin, p_cls)), 4)
            except Exception:
                cls_entry["brier_score"] = None
        per_class.append(cls_entry)

    result: Dict[str, Any] = {
        "accuracy": round(acc * 100.0, 2),
        "balanced_accuracy": round(bal_acc * 100.0, 2),
        "macro_precision": round(macro_prec * 100.0, 2),
        "macro_recall": round(macro_rec * 100.0, 2),
        "macro_f1": round(macro_f1 * 100.0, 2),
        "weighted_f1": round(weighted_f1 * 100.0, 2),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "total_instances": int(len(y_true_arr)),
    }

    # Probability-dependent metrics
    if y_proba is not None and y_proba.shape[1] == len(classes):
        try:
            p_norm = np.clip(y_proba, 1e-7, 1.0 - 1e-7)
            p_norm = p_norm / p_norm.sum(axis=1, keepdims=True)
            ll = float(log_loss(y_true_arr, p_norm, labels=classes))
            result["log_loss"] = round(ll, 4)
        except Exception:
            result["log_loss"] = None

        try:
            y_bin_mat = label_binarize(y_true_arr, classes=classes)
            result["macro_roc_auc"] = round(float(roc_auc_score(y_bin_mat, y_proba, average="macro", multi_class="ovr")), 4)
            result["weighted_roc_auc"] = round(float(roc_auc_score(y_bin_mat, y_proba, average="weighted", multi_class="ovr")), 4)
        except Exception:
            result["macro_roc_auc"] = None
            result["weighted_roc_auc"] = None

        # Dropout-specific calibration & risk evaluation
        if "Dropout" in classes:
            d_idx = classes.index("Dropout")
            y_drop = (y_true_arr == "Dropout").astype(int)
            p_drop = y_proba[:, d_idx]
            drop_cm = confusion_matrix(y_drop, (y_pred_arr == "Dropout").astype(int), labels=[0, 1])
            tn, fp, fn, tp = [int(x) for x in drop_cm.ravel()]
            fpr = fp / max(1, fp + tn)
            fnr = fn / max(1, fn + tp)

            prob_true, prob_pred = calibration_curve(y_drop, p_drop, n_bins=8, strategy="quantile")
            result["dropout_metrics"] = {
                "precision": round(float(precision_score(y_drop, y_pred_arr == "Dropout", zero_division=0)) * 100.0, 2),
                "recall": round(float(recall_score(y_drop, y_pred_arr == "Dropout", zero_division=0)) * 100.0, 2),
                "f1_score": round(float(f1_score(y_drop, y_pred_arr == "Dropout", zero_division=0)) * 100.0, 2),
                "false_positive_rate": round(fpr * 100.0, 2),
                "false_negative_rate": round(fnr * 100.0, 2),
                "roc_auc": per_class[d_idx].get("roc_auc"),
                "pr_auc": per_class[d_idx].get("pr_auc"),
                "brier_score": per_class[d_idx].get("brier_score"),
                "ece": compute_ece(y_drop, p_drop, n_bins=8),
                "calibration_curve": [
                    {"mean_predicted": round(float(mp), 4), "fraction_positive": round(float(fp_val), 4)}
                    for mp, fp_val in zip(prob_pred, prob_true)
                ],
            }

    return result


def evaluate_threshold_tradeoffs(y_true: np.ndarray, p_dropout: np.ndarray) -> List[Dict[str, Any]]:
    """Evaluate dropout risk cutoffs against counseling capacity (alert volume) and recall/precision."""
    y_drop = (np.asarray(y_true) == "Dropout").astype(int)
    rows = []
    n = len(y_drop)
    for thresh in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        flagged = (p_dropout >= thresh).astype(int)
        tp = int(((flagged == 1) & (y_drop == 1)).sum())
        fp = int(((flagged == 1) & (y_drop == 0)).sum())
        fn = int(((flagged == 0) & (y_drop == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append({
            "threshold": thresh,
            "flagged_pct": round(float(flagged.sum()) / max(1, n) * 100.0, 2),
            "flagged_count": int(flagged.sum()),
            "dropout_recall": round(rec * 100.0, 2),
            "dropout_precision": round(prec * 100.0, 2),
            "dropout_f1": round(f1 * 100.0, 2),
            "missed_dropouts": fn,
        })
    return rows


def evaluate_subgroup_fairness(
    X_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Audit classification performance across demographic and financial subgroups."""
    subgroups: Dict[str, Any] = {}
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    checks = []
    if "Gender" in X_test.columns:
        checks.append(("Gender", {0: "Female (0)", 1: "Male (1)"}, X_test["Gender"].to_numpy()))
    if "Scholarship holder" in X_test.columns:
        checks.append(("Scholarship holder", {0: "Non-Scholar (0)", 1: "Scholar (1)"}, X_test["Scholarship holder"].to_numpy()))
    if "International" in X_test.columns:
        checks.append(("International", {0: "Domestic (0)", 1: "International (1)"}, X_test["International"].to_numpy()))
    if "Age at enrollment" in X_test.columns:
        age_grp = (X_test["Age at enrollment"].to_numpy() > 21).astype(int)
        checks.append(("Age Bracket", {0: "Traditional (<=21)", 1: "Mature (>21)"}, age_grp))

    for group_name, label_map, values in checks:
        group_metrics = {}
        for code, label in label_map.items():
            mask = values == code
            cnt = int(mask.sum())
            if cnt < 5:
                continue
            yt = y_true_arr[mask]
            yp = y_pred_arr[mask]
            y_drop = (yt == "Dropout").astype(int)
            yp_drop = (yp == "Dropout").astype(int)
            cm_bin = confusion_matrix(y_drop, yp_drop, labels=[0, 1])
            tn, fp, fn, tp = [int(x) for x in cm_bin.ravel()]
            group_metrics[label] = {
                "count": cnt,
                "actual_dropout_rate": round(float(y_drop.mean()) * 100.0, 2),
                "accuracy": round(float(accuracy_score(yt, yp)) * 100.0, 2),
                "macro_f1": round(float(f1_score(yt, yp, labels=TARGET_CLASSES, average="macro", zero_division=0)) * 100.0, 2),
                "dropout_recall": round(float(tp / max(1, tp + fn)) * 100.0, 2),
                "dropout_precision": round(float(tp / max(1, tp + fp)) * 100.0, 2),
                "dropout_fpr": round(float(fp / max(1, fp + tn)) * 100.0, 2),
            }
        subgroups[group_name] = group_metrics
    return subgroups


def perform_error_analysis(
    X_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Identify patterns in false negatives and class confusion pairs."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    misclassified = y_true_arr != y_pred_arr

    pair_counts: Dict[str, int] = {}
    for yt, yp in zip(y_true_arr[misclassified], y_pred_arr[misclassified]):
        key = f"{yt} -> {yp}"
        pair_counts[key] = pair_counts.get(key, 0) + 1

    sorted_pairs = [
        {"transition": k, "count": v, "share_of_errors_pct": round(v / max(1, int(misclassified.sum())) * 100.0, 2)}
        for k, v in sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)
    ]

    fn_dropout_mask = (y_true_arr == "Dropout") & (y_pred_arr != "Dropout")
    tp_dropout_mask = (y_true_arr == "Dropout") & (y_pred_arr == "Dropout")

    fn_profile: Dict[str, Any] = {}
    compare_cols = [
        "Admission grade",
        "Age at enrollment",
        "Tuition fees up to date",
        "Curricular units 1st sem (approved)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
    ]
    for col in compare_cols:
        if col in X_test.columns:
            fn_profile[col] = {
                "missed_dropout_mean": round(float(X_test.loc[fn_dropout_mask, col].mean()), 2) if fn_dropout_mask.sum() > 0 else None,
                "detected_dropout_mean": round(float(X_test.loc[tp_dropout_mask, col].mean()), 2) if tp_dropout_mask.sum() > 0 else None,
            }

    return {
        "total_test_samples": int(len(y_true_arr)),
        "total_errors": int(misclassified.sum()),
        "error_rate_pct": round(float(misclassified.mean()) * 100.0, 2),
        "confusion_transitions": sorted_pairs,
        "dropout_false_negatives_count": int(fn_dropout_mask.sum()),
        "dropout_false_negative_profile": fn_profile,
    }


def compute_global_permutation_importance(
    pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    n_repeats: int = 8,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Compute global feature importance via permutation on unseen test data."""
    res = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="f1_macro",
        n_jobs=1,
    )
    items = []
    for idx, col in enumerate(X_test.columns):
        items.append({
            "feature": col,
            "importance_mean": round(float(res.importances_mean[idx]), 5),
            "importance_std": round(float(res.importances_std[idx]), 5),
        })
    items.sort(key=lambda x: x["importance_mean"], reverse=True)
    return items[:20]


def benchmark_inference_latency(pipeline, X_sample: pd.DataFrame) -> Dict[str, float]:
    """Measure single-student and batch inference latency in milliseconds."""
    single_row = X_sample.iloc[[0]]
    batch_100 = X_sample.iloc[: min(100, len(X_sample))]

    # Warm-up
    _ = pipeline.predict_proba(single_row)

    t0 = time.perf_counter()
    for _ in range(20):
        _ = pipeline.predict_proba(single_row)
    single_ms = (time.perf_counter() - t0) / 20.0 * 1000.0

    t1 = time.perf_counter()
    _ = pipeline.predict_proba(batch_100)
    batch_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "single_inference_ms": round(single_ms, 2),
        "batch_100_inference_ms": round(batch_ms, 2),
    }
