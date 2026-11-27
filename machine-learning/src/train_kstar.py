"""
Reproducible Weka KStar (K*) Training & Genuine Unseen Test Evaluation Pipeline.
Fixes the original training-resubstitution evaluation leak by strictly parsing
only '=== Error on test data ===' and verifying test matrix totals against N_test.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ML_DIR = os.path.join(BASE_DIR, "machine-learning")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from src.schema import (
    CHECKPOINT_SEM2,
    CHECKPOINTS,
    TARGET_CLASSES,
    TARGET_COLUMN,
    get_features_for_checkpoint,
    get_nominal_features,
    get_binary_features,
    normalize_dataframe_columns,
)

DATA_PATH = os.path.join(BASE_DIR, "dataset", "data.csv")
WEKA_LIB_DIR = os.path.join(BASE_DIR, "backend", "lib")
WEKA_JAR_PATH = os.path.join(WEKA_LIB_DIR, "weka.jar")
KSTAR_DIR = os.path.join(ML_DIR, "models", "kstar")
LEGACY_MODEL_PATH = os.path.join(ML_DIR, "models", "kstar.model")
LEGACY_METRICS_PATH = os.path.join(ML_DIR, "models", "kstar_metrics.json")
ARFF_DIR = os.path.join(BASE_DIR, "dataset", "arff")


def detect_java_executable() -> str | None:
    portable_win = os.path.join(WEKA_LIB_DIR, "jre", "bin", "java.exe")
    portable_nix = os.path.join(WEKA_LIB_DIR, "jre", "bin", "java")
    if os.path.exists(portable_win):
        return portable_win
    if os.path.exists(portable_nix):
        return portable_nix
    return shutil.which("java")


def export_checkpoint_arff(
    df_subset: pd.DataFrame,
    full_reference_df: pd.DataFrame,
    target_path: str,
    checkpoint: str = CHECKPOINT_SEM2,
    is_query: bool = False,
) -> None:
    features = get_features_for_checkpoint(checkpoint)
    nominal_set = set(get_nominal_features(checkpoint) + get_binary_features(checkpoint))

    lines = [f"@relation student_dropout_{checkpoint}\n\n"]
    for col in features:
        clean_col = f'"{col}"'
        if col in nominal_set:
            u_vals = sorted({str(int(x)) for x in full_reference_df[col].dropna().unique()})
            lines.append(f"@attribute {clean_col} {{{','.join(u_vals)}}}\n")
        else:
            lines.append(f"@attribute {clean_col} numeric\n")

    lines.append(f'@attribute "{TARGET_COLUMN}" {{Dropout,Enrolled,Graduate}}\n\n@data\n')

    for _, row in df_subset.iterrows():
        vals = []
        for col in features:
            v = row.get(col)
            if pd.isna(v) or v is None or v == "":
                vals.append("?")
            elif col in nominal_set:
                vals.append(str(int(float(v))))
            else:
                vals.append(str(float(v)))

        t_val = row.get(TARGET_COLUMN)
        if is_query or pd.isna(t_val) or t_val is None or t_val == "":
            vals.append("?")
        else:
            vals.append(str(t_val))
        lines.append(",".join(vals) + "\n")

    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def parse_weka_test_evaluation(output: str, expected_test_count: int) -> Dict[str, Any]:
    """
    Strictly parse ONLY the '=== Error on test data ===' section of Weka output.
    Raises ValueError if the test section cannot be found or confusion matrix counts mismatch.
    """
    marker = "=== Error on test data ==="
    if marker not in output:
        raise ValueError("Weka output missing '=== Error on test data ===' section. Refusing to parse training metrics.")

    test_section = output.split(marker, 1)[1]

    acc_match = re.search(r"Correctly Classified Instances\s+(\d+)\s+([\d\.]+)\s*%", test_section)
    kappa_match = re.search(r"Kappa statistic\s+([-\d\.]+)", test_section)
    mae_match = re.search(r"Mean absolute error\s+([\d\.]+)", test_section)
    rmse_match = re.search(r"Root mean squared error\s+([\d\.]+)", test_section)
    total_match = re.search(r"Total Number of Instances\s+(\d+)", test_section)

    if not acc_match:
        raise ValueError("Failed to parse test accuracy from Weka test evaluation section.")

    correct_count = int(acc_match.group(1))
    accuracy = round(float(acc_match.group(2)), 2)
    total_instances = int(total_match.group(1)) if total_match else expected_test_count
    if total_instances != expected_test_count:
        raise ValueError(f"Expected {expected_test_count} test instances, but Weka reported {total_instances}.")

    # Parse confusion matrix strictly inside test_section
    cm_match = re.search(
        r"=== Confusion Matrix ===\s*\n\s*a\s+b\s+c.*?\n(.*?)(?:\n\n|\Z)",
        test_section,
        re.DOTALL,
    )
    if not cm_match:
        raise ValueError("Failed to parse test confusion matrix from Weka output.")

    parsed_matrix: List[List[int]] = []
    for line in cm_match.group(1).strip().splitlines():
        parts = re.split(r"\s+", line.strip())
        if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit():
            parsed_matrix.append([int(parts[0]), int(parts[1]), int(parts[2])])

    if len(parsed_matrix) != 3 or sum(sum(r) for r in parsed_matrix) != expected_test_count:
        raise ValueError(f"Parsed confusion matrix {parsed_matrix} does not sum to {expected_test_count}.")

    # Parse Detailed Accuracy By Class strictly inside test_section
    detail_match = re.search(
        r"=== Detailed Accuracy By Class ===(.*?)(?:=== Confusion Matrix ===)",
        test_section,
        re.DOTALL,
    )
    if not detail_match:
        raise ValueError("Failed to parse Detailed Accuracy By Class from test_section.")

    per_class = []
    support_by_row = [sum(r) for r in parsed_matrix]
    for line in detail_match.group(1).strip().splitlines():
        line = line.strip()
        for cls_idx, cls in enumerate(TARGET_CLASSES):
            if line.endswith(cls):
                parts = re.split(r"\s+", line)
                # Weka format: TP_Rate FP_Rate Precision Recall F-Measure MCC ROC_Area PRC_Area Class
                per_class.append({
                    "class_name": cls,
                    "precision": round(float(parts[2]) * 100.0, 2),
                    "recall": round(float(parts[3]) * 100.0, 2),
                    "f1_score": round(float(parts[4]) * 100.0, 2),
                    "mcc": round(float(parts[5]), 4) if len(parts) > 5 else None,
                    "roc_auc": round(float(parts[6]), 4) if len(parts) > 6 else None,
                    "pr_auc": round(float(parts[7]), 4) if len(parts) > 7 else None,
                    "support": int(support_by_row[cls_idx]),
                })

    if len(per_class) != 3:
        raise ValueError("Could not parse all 3 classes from Detailed Accuracy By Class.")

    macro_prec = round(float(np.mean([c["precision"] for c in per_class])), 2)
    macro_rec = round(float(np.mean([c["recall"] for c in per_class])), 2)
    macro_f1 = round(float(np.mean([c["f1_score"] for c in per_class])), 2)

    return {
        "model_key": "kstar",
        "model_name": "K-Star (K*)",
        "algorithm": "weka.classifiers.lazy.KStar (-B 20 -M a)",
        "distance_metric": "Entropy-based transformation distance",
        "train_test_split": "Stratified 80:20 Split (seed=42)",
        "total_test_instances": total_instances,
        "correctly_classified": correct_count,
        "accuracy": accuracy,
        "balanced_accuracy": macro_rec,
        "error_rate": round(100.0 - accuracy, 2),
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "kappa": round(float(kappa_match.group(1)), 4) if kappa_match else None,
        "mae": round(float(mae_match.group(1)), 4) if mae_match else None,
        "rmse": round(float(rmse_match.group(1)), 4) if rmse_match else None,
        "classes": TARGET_CLASSES,
        "per_class": per_class,
        "detailed_class_metrics": [
            {
                "class_name": c["class_name"],
                "precision": round(c["precision"] / 100.0, 4),
                "recall": round(c["recall"] / 100.0, 4),
                "f1_score": round(c["f1_score"] / 100.0, 4),
                "roc_area": c["roc_auc"],
                "pr_area": c["pr_auc"],
            }
            for c in per_class
        ],
        "confusion_matrix": parsed_matrix,
    }


def train_and_evaluate_kstar(checkpoints: List[str] = CHECKPOINTS, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    java_exe = detect_java_executable()
    if not java_exe or not os.path.exists(WEKA_JAR_PATH):
        raise RuntimeError("Java or weka.jar not available for K-Star training.")

    os.makedirs(KSTAR_DIR, exist_ok=True)
    os.makedirs(ARFF_DIR, exist_ok=True)

    df = normalize_dataframe_columns(pd.read_csv(DATA_PATH, sep=";"))
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df[TARGET_COLUMN], random_state=random_state
    )

    classpath = os.path.join(WEKA_LIB_DIR, "*")
    results_by_checkpoint: Dict[str, Any] = {}

    for cp in checkpoints:
        train_arff = os.path.join(KSTAR_DIR, f"{cp}_train.arff")
        test_arff = os.path.join(KSTAR_DIR, f"{cp}_test.arff")
        header_arff = os.path.join(KSTAR_DIR, f"{cp}_header.arff")
        model_path = os.path.join(KSTAR_DIR, f"kstar_{cp}.model")

        export_checkpoint_arff(train_df, df, train_arff, checkpoint=cp, is_query=False)
        export_checkpoint_arff(test_df, df, test_arff, checkpoint=cp, is_query=False)
        # Lightweight header-only ARFF (0 instances) for fast WekaBridge startup
        export_checkpoint_arff(df.iloc[0:0], df, header_arff, checkpoint=cp, is_query=True)

        cmd = [
            java_exe,
            "-Xmx1024m",
            "-cp",
            classpath,
            "weka.classifiers.lazy.KStar",
            "-t",
            train_arff,
            "-T",
            test_arff,
            "-v",
            "-d",
            model_path,
        ]

        t0 = time.perf_counter()
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
        elapsed = round(time.perf_counter() - t0, 2)

        if res.returncode != 0:
            raise RuntimeError(f"Weka KStar failed for {cp}: {res.stderr}")

        parsed = parse_weka_test_evaluation(res.stdout, expected_test_count=len(test_df))
        parsed["checkpoint"] = cp
        parsed["train_eval_duration_sec"] = elapsed
        parsed["model_path"] = os.path.relpath(model_path, BASE_DIR).replace("\\", "/")
        parsed["artifact_size_kb"] = round(os.path.getsize(model_path) / 1024.0, 2)

        with open(model_path, "rb") as mf:
            parsed["artifact_sha256"] = hashlib.sha256(mf.read()).hexdigest()

        results_by_checkpoint[cp] = parsed
        print(f"[KStar:{cp}] Acc={parsed['accuracy']}% | MacroF1={parsed['macro_f1']}% | DropoutRecall={parsed['per_class'][0]['recall']}% | Time={elapsed}s")

    # Sync standard semester_2 paths for backward compatibility
    sem2 = results_by_checkpoint[CHECKPOINT_SEM2]
    shutil.copy2(os.path.join(KSTAR_DIR, f"kstar_{CHECKPOINT_SEM2}.model"), LEGACY_MODEL_PATH)
    shutil.copy2(os.path.join(KSTAR_DIR, f"{CHECKPOINT_SEM2}_train.arff"), os.path.join(ARFF_DIR, "train.arff"))
    shutil.copy2(os.path.join(KSTAR_DIR, f"{CHECKPOINT_SEM2}_test.arff"), os.path.join(ARFF_DIR, "test.arff"))

    metrics_payload = {
        **sem2,
        "checkpoints": results_by_checkpoint,
    }
    with open(LEGACY_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate_kstar()
