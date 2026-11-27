"""
Thread-Safe Genuine Weka KStar (K*) Classifier Service.
Uses a persistent WekaBridge Java worker pool per checkpoint with lock protection
for sub-20ms genuine entropy-distance classification, plus isolated temp ARFF fallback.
"""

from __future__ import annotations

import atexit
import datetime
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Dict, Optional

import pandas as pd

from backend.config import BASE_DIR, DEFAULT_DATASET_PATH, MODELS_DIR
from src.schema import (
    CHECKPOINT_SEM2,
    CHECKPOINTS,
    TARGET_CLASSES,
    get_features_for_checkpoint,
    get_nominal_features,
    get_binary_features,
    normalize_dataframe_columns,
)
from src.train_kstar import (
    detect_java_executable,
    export_checkpoint_arff,
    parse_weka_test_evaluation,
    train_and_evaluate_kstar,
)

logger = logging.getLogger(__name__)

WEKA_LIB_DIR = os.path.join(BASE_DIR, "backend", "lib")
WEKA_JAVA_DIR = os.path.join(BASE_DIR, "backend", "java")
WEKA_JAR_PATH = os.path.join(WEKA_LIB_DIR, "weka.jar")
KSTAR_DIR = os.path.join(MODELS_DIR, "kstar")
LEGACY_MODEL_PATH = os.path.join(MODELS_DIR, "kstar.model")
METRICS_CACHE_PATH = os.path.join(MODELS_DIR, "kstar_metrics.json")
ARFF_DIR = os.path.join(BASE_DIR, "dataset", "arff")


class _WekaWorker:
    """Thread-locked persistent Java worker process for a specific checkpoint KStar model."""

    def __init__(self, java_exe: str, classpath: str, model_path: str, header_arff: str):
        self.java_exe = java_exe
        self.classpath = classpath
        self.model_path = model_path
        self.header_arff = header_arff
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None

    def _ensure_started(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        cmd = [
            self.java_exe,
            "-Xmx512m",
            "-cp",
            self.classpath,
            "WekaBridge",
            self.model_path,
            self.header_arff,
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready_line = self.proc.stdout.readline().strip() if self.proc.stdout else ""
        if ready_line != "READY":
            err = self.proc.stderr.read() if self.proc.stderr else ""
            self.stop()
            raise RuntimeError(f"WekaBridge failed to start: {ready_line} | {err}")

    def predict_line(self, csv_line: str) -> Dict[str, Any]:
        with self.lock:
            self._ensure_started()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(csv_line + "\n")
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
            if not resp:
                self.stop()
                raise RuntimeError("Empty response from WekaBridge worker.")
            data = json.loads(resp)
            if not data.get("success"):
                raise RuntimeError(data.get("error", "Unknown WekaBridge inference error"))
            return data

    def stop(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            finally:
                self.proc = None


class KStarService:
    def __init__(self):
        self.java_executable = detect_java_executable()
        self.has_java = bool(self.java_executable and self._verify_java(self.java_executable))
        self.has_weka_jar = os.path.exists(WEKA_JAR_PATH)
        self.has_bridge_class = os.path.exists(os.path.join(WEKA_JAVA_DIR, "WekaBridge.class"))
        self.cached_metrics = self._load_cached_metrics()
        self.recent_predictions: list[dict] = []
        self._workers: Dict[str, _WekaWorker] = {}
        self._workers_lock = threading.Lock()
        self._ref_df_cache: Optional[pd.DataFrame] = None
        atexit.register(self.shutdown_workers)

    def _verify_java(self, java_path: str) -> bool:
        try:
            res = subprocess.run([java_path, "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
            return res.returncode == 0
        except Exception:
            return False

    def _load_cached_metrics(self) -> Optional[Dict[str, Any]]:
        if os.path.exists(METRICS_CACHE_PATH):
            try:
                with open(METRICS_CACHE_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    def _get_classpath(self) -> str:
        sep = ";" if os.name == "nt" else ":"
        return f"{WEKA_JAVA_DIR}{sep}{os.path.join(WEKA_LIB_DIR, '*')}"

    def _get_reference_df(self) -> pd.DataFrame:
        if self._ref_df_cache is None:
            self._ref_df_cache = normalize_dataframe_columns(pd.read_csv(DEFAULT_DATASET_PATH, sep=";"))
        return self._ref_df_cache

    def _resolve_model_and_header(self, checkpoint: str) -> tuple[str, str]:
        cp_model = os.path.join(KSTAR_DIR, f"kstar_{checkpoint}.model")
        cp_header = os.path.join(KSTAR_DIR, f"{checkpoint}_header.arff")
        if os.path.exists(cp_model) and os.path.exists(cp_header):
            return cp_model, cp_header
        if checkpoint == CHECKPOINT_SEM2 and os.path.exists(LEGACY_MODEL_PATH):
            test_arff = os.path.join(ARFF_DIR, "test.arff")
            if os.path.exists(test_arff):
                return LEGACY_MODEL_PATH, test_arff
        raise FileNotFoundError(f"KStar model artifacts not found for checkpoint '{checkpoint}'.")

    def _get_worker(self, checkpoint: str) -> _WekaWorker:
        with self._workers_lock:
            if checkpoint not in self._workers:
                model_path, header_path = self._get_model_paths(checkpoint)
                assert self.java_executable is not None
                self._workers[checkpoint] = _WekaWorker(
                    self.java_executable,
                    self._get_classpath(),
                    model_path,
                    header_path,
                )
            return self._workers[checkpoint]

    def _get_model_paths(self, checkpoint: str) -> tuple[str, str]:
        return self._resolve_model_and_header(checkpoint)

    def shutdown_workers(self):
        with self._workers_lock:
            for w in self._workers.values():
                w.stop()
            self._workers.clear()

    def get_runtime_status(self) -> Dict[str, Any]:
        self.java_executable = detect_java_executable()
        self.has_java = bool(self.java_executable and self._verify_java(self.java_executable))
        self.has_weka_jar = os.path.exists(WEKA_JAR_PATH)
        self.has_bridge_class = os.path.exists(os.path.join(WEKA_JAVA_DIR, "WekaBridge.class"))
        is_ready = self.has_java and self.has_weka_jar
        model_trained = os.path.exists(os.path.join(KSTAR_DIR, "kstar_semester_2.model")) or os.path.exists(LEGACY_MODEL_PATH)

        return {
            "algorithm": "KStar (K*) Instance-Based Classifier",
            "library": "Weka Machine Learning Workbench (Java)",
            "java_available": self.has_java,
            "weka_jar_available": self.has_weka_jar,
            "bridge_worker_available": self.has_bridge_class,
            "is_ready": is_ready,
            "is_trained": model_trained,
            "status": "ready" if is_ready else "pending_weka_java",
        }

    def train_model(self, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
        status = self.get_runtime_status()
        if not status["is_ready"]:
            return {
                "success": False,
                "status": "pending_weka_java",
                "error": "Java Runtime Environment or weka.jar is not configured.",
                "details": status,
            }
        try:
            self.shutdown_workers()
            payload = train_and_evaluate_kstar(checkpoints=CHECKPOINTS, test_size=test_size, random_state=random_state)
            self.cached_metrics = payload
            return {
                "success": True,
                "status": "trained",
                "message": "Weka KStar trained and genuinely evaluated on stratified 80:20 unseen test split.",
                "metrics": payload,
            }
        except Exception as e:
            logger.exception("KStar training failed")
            return {"success": False, "error": f"KStar training failed: {str(e)}"}

    def _format_bridge_line(self, feature_dict: Dict[str, Any], checkpoint: str) -> str:
        features = get_features_for_checkpoint(checkpoint)
        nominal_set = set(get_nominal_features(checkpoint) + get_binary_features(checkpoint))
        vals = []
        for col in features:
            v = feature_dict.get(col)
            if v is None or v == "" or pd.isna(v):
                vals.append("?")
            elif col in nominal_set:
                vals.append(str(int(float(v))))
            else:
                vals.append(str(float(v)))
        vals.append("?")  # Target placeholder
        return ",".join(vals)

    def _predict_cli_isolated(self, feature_dict: Dict[str, Any], checkpoint: str) -> Dict[str, Any]:
        """Thread-safe fallback using an isolated temporary ARFF file (never shared query.arff)."""
        model_path, _ = self._resolve_model_and_header(checkpoint)
        ref_df = self._get_reference_df()
        features = get_features_for_checkpoint(checkpoint)
        row = {col: feature_dict.get(col) for col in features}
        query_df = pd.DataFrame([row])

        os.makedirs(ARFF_DIR, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".arff", delete=False, dir=ARFF_DIR) as tmp:
            temp_arff = tmp.name

        try:
            export_checkpoint_arff(query_df, ref_df, temp_arff, checkpoint=checkpoint, is_query=True)
            assert self.java_executable is not None
            cmd = [
                self.java_executable,
                "-Xmx512m",
                "-cp",
                os.path.join(WEKA_LIB_DIR, "*"),
                "weka.classifiers.lazy.KStar",
                "-l",
                model_path,
                "-T",
                temp_arff,
                "-p",
                "0",
                "-distribution",
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30, check=True)
            out = res.stdout
            # Matches both "1 1:? 2:Enrolled 0,*0.996,0.004" and "1 ? 2:Enrolled ..."
            dist_match = re.search(r"1\s+(?:\d+:)?\?\s+\d+:([A-Za-z]+)\s+([\*0-9\.,]+)", out)
            if not dist_match:
                raise RuntimeError(f"Failed to parse Weka CLI prediction output: {out[:200]}")

            pred_class = dist_match.group(1)
            parts = [float(p) for p in dist_match.group(2).replace("*", "").split(",")]
            if len(parts) != 3:
                raise RuntimeError(f"Unexpected class probability vector length: {parts}")

            probs = {
                cls: round(parts[i] * 100.0, 2) for i, cls in enumerate(TARGET_CLASSES)
            }
            return {"success": True, "predicted_class": pred_class, "probabilities": probs}
        finally:
            if os.path.exists(temp_arff):
                os.remove(temp_arff)

    def predict(self, feature_dict: Dict[str, Any], checkpoint: str = CHECKPOINT_SEM2) -> Dict[str, Any]:
        status = self.get_runtime_status()
        if not status["is_ready"]:
            return {
                "success": False,
                "status": "pending_weka_java",
                "error": "Weka / Java environment is not available.",
            }

        try:
            if self.has_bridge_class:
                try:
                    worker = self._get_worker(checkpoint)
                    csv_line = self._format_bridge_line(feature_dict, checkpoint)
                    raw = worker.predict_line(csv_line)
                except Exception as bridge_err:
                    logger.warning("WekaBridge error (%s); falling back to isolated ARFF CLI execution.", bridge_err)
                    raw = self._predict_cli_isolated(feature_dict, checkpoint)
            else:
                raw = self._predict_cli_isolated(feature_dict, checkpoint)

            pred_class = raw["predicted_class"]
            probs = raw["probabilities"]
            dropout_prob = probs.get("Dropout", 0.0)

            if dropout_prob >= 50.0:
                risk_level = "High"
                recommendation = "Immediate Intervention Advised: Student exhibits elevated risk of course discontinuation."
            elif dropout_prob >= 30.0:
                risk_level = "Moderate"
                recommendation = "Progress Monitoring Advised: Student shows mixed completion signals."
            else:
                risk_level = "Low"
                recommendation = "Positive Academic Trajectory: Student displays steady academic momentum."

            record = {
                "id": len(self.recent_predictions) + 1,
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "checkpoint": checkpoint,
                "predicted_class": pred_class,
                "probabilities": probs,
                "risk_level": risk_level,
                "recommendation": recommendation,
                "student_profile": {
                    "admission_grade": feature_dict.get("Admission grade"),
                    "age": feature_dict.get("Age at enrollment"),
                    "sem1_approved": feature_dict.get("Curricular units 1st sem (approved)"),
                    "sem2_approved": feature_dict.get("Curricular units 2nd sem (approved)"),
                },
            }
            self.recent_predictions.insert(0, record)
            self.recent_predictions = self.recent_predictions[:20]

            return {"success": True, "status": "predicted", **record}
        except Exception as e:
            logger.exception("KStar prediction failed")
            return {"success": False, "error": f"KStar prediction failed: {str(e)}"}

    def get_metrics(self) -> Dict[str, Any]:
        status = self.get_runtime_status()
        if not status["is_ready"]:
            return {"is_trained": False, "status": "pending_weka_java", "message": "Weka environment pending."}
        if not self.cached_metrics:
            self.cached_metrics = self._load_cached_metrics()
        if not self.cached_metrics:
            return {"is_trained": False, "status": "untrained", "message": "KStar evaluation metrics not yet generated."}
        return {"is_trained": True, "status": "active", **(self.cached_metrics or {})}

    def get_recent_predictions(self):
        return self.recent_predictions


kstar_service = KStarService()
