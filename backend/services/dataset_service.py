"""
Dataset loading, validation, exploration, and authoritative data dictionary service.
Strictly separates immutable benchmark dataset from user-uploaded exploration datasets.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.config import (
    DATA_DICTIONARY_PATH,
    DEFAULT_CLUSTERING_FEATURES,
    DEFAULT_DATASET_PATH,
    EXPECTED_FEATURES,
    METADATA_PATH,
    TARGET_COLUMN,
)
from backend.services.registry_service import registry_service
from src.schema import normalize_dataframe_columns


class DatasetService:
    def __init__(self, dataset_path: str = DEFAULT_DATASET_PATH):
        self._lock = threading.Lock()
        self.benchmark_path = DEFAULT_DATASET_PATH
        self.active_dataset_path = dataset_path
        self.active_dataset_label = "UCI Official Benchmark Dataset"
        self.is_custom_upload = False
        self._df: pd.DataFrame | None = None
        self._benchmark_df: pd.DataFrame | None = None
        self._load_metadata()
        self.load_dataset(dataset_path, is_custom=False)

    def _load_metadata(self):
        self.metadata: Dict[str, Any] = {}
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

    def _read_tabular_file(self, path_to_load: str) -> pd.DataFrame:
        if not os.path.exists(path_to_load):
            raise FileNotFoundError(f"Dataset file not found at {path_to_load}")
        if path_to_load.endswith(".xlsx") or path_to_load.endswith(".xls"):
            df = pd.read_excel(path_to_load)
        else:
            try:
                df = pd.read_csv(path_to_load, sep=";")
                if df.shape[1] == 1:
                    df = pd.read_csv(path_to_load, sep=",")
            except Exception:
                df = pd.read_csv(path_to_load, sep=",")
        return normalize_dataframe_columns(df)

    def load_dataset(self, file_path: str | None = None, is_custom: bool = False, label: str | None = None) -> pd.DataFrame:
        path_to_load = file_path or self.benchmark_path
        df = self._read_tabular_file(path_to_load)
        with self._lock:
            self._df = df
            self.active_dataset_path = path_to_load
            self.is_custom_upload = is_custom
            self.active_dataset_label = label or (
                f"Uploaded Cohort ({os.path.basename(path_to_load)})" if is_custom else "UCI Official Benchmark Dataset"
            )
            if not is_custom and self._benchmark_df is None:
                self._benchmark_df = df.copy()
        return df

    def reset_to_benchmark(self) -> pd.DataFrame:
        return self.load_dataset(self.benchmark_path, is_custom=False, label="UCI Official Benchmark Dataset")

    def get_dataframe(self) -> pd.DataFrame:
        with self._lock:
            if self._df is None:
                self._df = self._read_tabular_file(self.active_dataset_path)
            return self._df.copy()

    def get_benchmark_dataframe(self) -> pd.DataFrame:
        """Always returns the immutable UCI benchmark dataset (never mutated by exploration uploads)."""
        with self._lock:
            if self._benchmark_df is None:
                self._benchmark_df = self._read_tabular_file(self.benchmark_path)
            return self._benchmark_df.copy()

    def validate_dataset(self, df: pd.DataFrame, require_target: bool = True) -> Dict[str, Any]:
        cols = set(str(c).strip().replace("\t", "") for c in df.columns)
        missing_features = [f for f in EXPECTED_FEATURES if f not in cols]
        has_target = TARGET_COLUMN in cols
        is_valid = len(missing_features) == 0 and (has_target or not require_target)
        return {
            "is_valid": is_valid,
            "total_columns": int(len(df.columns)),
            "total_rows": int(len(df)),
            "has_target": has_target,
            "missing_features": missing_features,
            "matched_features_count": len(EXPECTED_FEATURES) - len(missing_features),
        }

    def get_data_dictionary(self) -> Dict[str, Any]:
        if os.path.exists(DATA_DICTIONARY_PATH):
            with open(DATA_DICTIONARY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def get_summary(self) -> Dict[str, Any]:
        df = self.get_dataframe()
        total_records = int(len(df))
        total_features = int(len(df.columns) - 1) if TARGET_COLUMN in df.columns else int(len(df.columns))

        target_dist = {}
        if TARGET_COLUMN in df.columns:
            counts = df[TARGET_COLUMN].value_counts().to_dict()
            for cls, cnt in counts.items():
                target_dist[cls] = {
                    "count": int(cnt),
                    "percentage": round(float((cnt / max(1, total_records)) * 100), 2),
                }

        columns_info = []
        for col in df.columns:
            missing = int(df[col].isna().sum())
            dtype = str(df[col].dtype)
            is_num = bool(pd.api.types.is_numeric_dtype(df[col]))
            col_stat: Dict[str, Any] = {
                "name": col,
                "dtype": dtype,
                "missing_count": missing,
                "is_target": col == TARGET_COLUMN,
                "is_numeric": is_num,
            }
            if is_num and col != TARGET_COLUMN and df[col].notna().any():
                col_stat["min"] = float(round(df[col].min(), 2))
                col_stat["max"] = float(round(df[col].max(), 2))
                col_stat["mean"] = float(round(df[col].mean(), 2))
            columns_info.append(col_stat)

        preview_rows = df.head(15).replace({np.nan: None}).to_dict(orient="records")

        academic_highlights = {}
        for metric in [
            "Admission grade",
            "Age at enrollment",
            "Curricular units 1st sem (approved)",
            "Curricular units 2nd sem (approved)",
        ]:
            if metric in df.columns and df[metric].notna().any():
                academic_highlights[metric] = {
                    "mean": float(round(df[metric].mean(), 2)),
                    "min": float(round(df[metric].min(), 2)),
                    "max": float(round(df[metric].max(), 2)),
                    "std": float(round(df[metric].std(), 2)),
                }

        return {
            "dataset_label": self.active_dataset_label,
            "is_custom_upload": self.is_custom_upload,
            "total_records": total_records,
            "total_features": total_features,
            "has_target": TARGET_COLUMN in df.columns,
            "target_distribution": target_dist,
            "academic_highlights": academic_highlights,
            "columns": columns_info,
            "preview": preview_rows,
            "recommended_clustering_features": DEFAULT_CLUSTERING_FEATURES,
            "feature_categories": self.metadata.get("feature_categories", {}),
            "audit_summary": registry_service.get_dataset_audit(),
        }

    def get_sample_students(self, count: int = 6) -> List[Dict[str, Any]]:
        df = self.get_benchmark_dataframe()
        samples = []
        if TARGET_COLUMN in df.columns:
            for target_val in ["Dropout", "Graduate", "Enrolled"]:
                sub = df[df[TARGET_COLUMN] == target_val]
                if not sub.empty:
                    samples.extend(sub.head(2).to_dict(orient="records"))
        else:
            samples = df.head(count).to_dict(orient="records")
        return samples[:count]

    def get_correlations(self) -> List[Dict[str, Any]]:
        df = self.get_dataframe()
        if TARGET_COLUMN not in df.columns:
            return []

        sub = df[df[TARGET_COLUMN].isin(["Graduate", "Dropout"])].copy()
        if sub.empty:
            return []
        sub["_target_binary"] = (sub[TARGET_COLUMN] == "Graduate").astype(int)

        corrs = []
        for col in sub.columns:
            if col not in [TARGET_COLUMN, "_target_binary"] and pd.api.types.is_numeric_dtype(sub[col]):
                c = sub[col].corr(sub["_target_binary"])
                if not pd.isna(c):
                    corrs.append({
                        "feature": col,
                        "correlation": round(float(c), 3),
                        "abs_correlation": round(abs(float(c)), 3),
                        "impact": "Increases Graduation Likelihood" if c > 0 else "Increases Dropout Risk",
                    })
        corrs.sort(key=lambda x: x["abs_correlation"], reverse=True)
        return corrs[:12]


dataset_service = DatasetService()
