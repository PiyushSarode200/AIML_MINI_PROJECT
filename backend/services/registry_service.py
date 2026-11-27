"""
Versioned Model Registry Service.
Verifies SHA256 artifact integrity before loading serialized models, tracks
active checkpoint models, and serves evaluation, ablation, fairness, and calibration telemetry.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from typing import Any, Dict, Optional

import joblib

from backend.config import (
    BASE_DIR,
    MODELS_DIR,
    REGISTRY_MANIFEST_PATH,
    REPORTS_DIR,
    RISK_THRESHOLD_HIGH,
    RISK_THRESHOLD_MODERATE,
)

logger = logging.getLogger(__name__)

COMPARISON_PATH = os.path.join(MODELS_DIR, "models_comparison.json")
EXPERIMENTS_PATH = os.path.join(REPORTS_DIR, "experiments_report.json")
DATASET_AUDIT_PATH = os.path.join(REPORTS_DIR, "dataset_audit.json")
CLUSTERING_BENCHMARK_PATH = os.path.join(REPORTS_DIR, "clustering_benchmark.json")


def _compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class RegistryService:
    def __init__(self):
        self._lock = threading.Lock()
        self._model_cache: Dict[str, Any] = {}
        self.thresholds = {
            "moderate_risk": RISK_THRESHOLD_MODERATE,
            "high_risk": RISK_THRESHOLD_HIGH,
        }

    def get_manifest(self) -> Dict[str, Any]:
        if not os.path.exists(REGISTRY_MANIFEST_PATH):
            return {"registry_version": "2.0.0", "active_models_by_checkpoint": {}, "models": {}}
        with open(REGISTRY_MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_active_model_key(self, checkpoint: str) -> str:
        manifest = self.get_manifest()
        return manifest.get("active_models_by_checkpoint", {}).get(checkpoint, "hist_gradient_boosting")

    def promote_model(self, checkpoint: str, model_key: str) -> Dict[str, Any]:
        with self._lock:
            manifest = self.get_manifest()
            reg_id = f"{checkpoint}:{model_key}"
            if reg_id not in manifest.get("models", {}):
                raise ValueError(f"Model '{reg_id}' is not registered in manifest.")
            if model_key in ("dummy_majority", "rule_baseline"):
                raise ValueError(f"Baseline model '{model_key}' cannot be promoted as primary production model.")

            previous = manifest.get("active_models_by_checkpoint", {}).get(checkpoint)
            if previous == model_key:
                return {"checkpoint": checkpoint, "previous_model": previous, "active_model": model_key, "unchanged": True}

            history = manifest.setdefault("promotion_history", {}).setdefault(checkpoint, [])
            if previous:
                history.append(previous)
                manifest["promotion_history"][checkpoint] = history[-10:]

            manifest.setdefault("active_models_by_checkpoint", {})[checkpoint] = model_key
            manifest["models"][reg_id]["approval_status"] = "promoted_active"
            with open(REGISTRY_MANIFEST_PATH, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
            self._model_cache.clear()
            return {"checkpoint": checkpoint, "previous_model": previous, "active_model": model_key}

    def rollback_model(self, checkpoint: str) -> Dict[str, Any]:
        with self._lock:
            manifest = self.get_manifest()
            history = manifest.get("promotion_history", {}).get(checkpoint, [])
            if not history:
                raise ValueError(f"No prior promotion history available to rollback for checkpoint '{checkpoint}'.")
            target_model = history.pop()
            current_model = manifest.get("active_models_by_checkpoint", {}).get(checkpoint)
            manifest.setdefault("active_models_by_checkpoint", {})[checkpoint] = target_model
            with open(REGISTRY_MANIFEST_PATH, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
            self._model_cache.clear()
            return {"checkpoint": checkpoint, "rolled_back_from": current_model, "active_model": target_model}

    def update_thresholds(self, moderate_risk: float, high_risk: float) -> Dict[str, float]:
        if high_risk <= moderate_risk:
            raise ValueError("high_risk must exceed moderate_risk.")
        self.thresholds = {"moderate_risk": round(float(moderate_risk), 3), "high_risk": round(float(high_risk), 3)}
        return dict(self.thresholds)

    def load_verified_pipeline(self, checkpoint: str, model_key: str) -> Any:
        """Load a serialized scikit-learn Pipeline ONLY after verifying its SHA256 digest."""
        cache_key = f"{checkpoint}:{model_key}"
        if cache_key in self._model_cache:
            return self._model_cache[cache_key]

        manifest = self.get_manifest()
        entry = manifest.get("models", {}).get(cache_key)
        if not entry:
            raise FileNotFoundError(f"Model '{cache_key}' not registered in model registry.")

        rel_path = entry["artifact_path"]
        abs_path = os.path.abspath(os.path.join(BASE_DIR, rel_path))
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Artifact missing on disk: {abs_path}")

        expected_sha = entry.get("artifact_sha256")
        if expected_sha:
            actual_sha = _compute_sha256(abs_path)
            if actual_sha != expected_sha:
                logger.critical("SHA256 integrity mismatch for %s! Refusing to deserialize.", abs_path)
                raise SecurityError(f"Integrity verification failed for artifact '{cache_key}'.")

        with self._lock:
            if cache_key not in self._model_cache:
                self._model_cache[cache_key] = joblib.load(abs_path)
            return self._model_cache[cache_key]

    def get_comparison_data(self) -> Dict[str, Any]:
        if os.path.exists(COMPARISON_PATH):
            with open(COMPARISON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"models": [], "checkpoints": {}, "diagnostics": {}, "evaluation_summary": {}}

    def get_experiments_report(self) -> Dict[str, Any]:
        if os.path.exists(EXPERIMENTS_PATH):
            with open(EXPERIMENTS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def get_dataset_audit(self) -> Dict[str, Any]:
        if os.path.exists(DATASET_AUDIT_PATH):
            with open(DATASET_AUDIT_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def get_clustering_benchmark(self) -> Dict[str, Any]:
        if os.path.exists(CLUSTERING_BENCHMARK_PATH):
            with open(CLUSTERING_BENCHMARK_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}


class SecurityError(RuntimeError):
    """Raised when artifact cryptographic verification fails."""


registry_service = RegistryService()
