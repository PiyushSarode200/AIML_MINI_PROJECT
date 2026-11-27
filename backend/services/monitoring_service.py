"""
Operational Monitoring, Prediction Drift, and System Audit Telemetry Service.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.database import get_db_session
from backend.db_models import AcademicRecord, AuditEvent, PredictionLog
from backend.services.dataset_service import dataset_service
from src.schema import DEFAULT_CLUSTERING_FEATURES


class MonitoringService:
    def get_operational_metrics(self) -> Dict[str, Any]:
        with get_db_session() as db:
            logs = db.query(PredictionLog).order_by(PredictionLog.created_at.desc()).limit(500).all()
            total_preds = db.query(PredictionLog).count()

            latencies = [l.latency_ms for l in logs if l.latency_ms is not None]
            avg_latency = round(float(np.mean(latencies)), 2) if latencies else 0.0
            p95_latency = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0

            model_usage: Dict[str, int] = {}
            checkpoint_usage: Dict[str, int] = {}
            risk_dist: Dict[str, int] = {"High": 0, "Moderate": 0, "Low": 0}
            class_dist: Dict[str, int] = {"Dropout": 0, "Enrolled": 0, "Graduate": 0}
            missing_rates = []

            for l in logs:
                model_usage[l.model_key] = model_usage.get(l.model_key, 0) + 1
                checkpoint_usage[l.checkpoint] = checkpoint_usage.get(l.checkpoint, 0) + 1
                risk_dist[l.risk_level] = risk_dist.get(l.risk_level, 0) + 1
                class_dist[l.predicted_class] = class_dist.get(l.predicted_class, 0) + 1
                missing_rates.append(l.missing_features_count)

            recent_audits = db.query(AuditEvent).order_by(AuditEvent.created_at.desc()).limit(25).all()
            audits_list = [
                {
                    "id": a.id,
                    "actor": a.actor_username,
                    "action": a.action,
                    "resource_type": a.resource_type,
                    "resource_id": a.resource_id,
                    "details": json.loads(a.details_json) if a.details_json else {},
                    "created_at": a.created_at.isoformat() if a.created_at else None,
                }
                for a in recent_audits
            ]

            # Compute real observed-outcome accuracy strictly from recorded ground-truth student outcomes
            observed_pairs = []
            records_with_outcomes = (
                db.query(AcademicRecord)
                .filter(AcademicRecord.observed_outcome.isnot(None))
                .all()
            )
            for rec in records_with_outcomes:
                latest_pred = (
                    db.query(PredictionLog)
                    .filter(PredictionLog.student_id == rec.student_id)
                    .order_by(PredictionLog.created_at.desc())
                    .first()
                )
                if latest_pred and latest_pred.predicted_class != "Abstained":
                    observed_pairs.append(latest_pred.predicted_class == rec.observed_outcome)

            observed_eval = {
                "evaluated_students_count": len(observed_pairs),
                "observed_accuracy_pct": round(sum(observed_pairs) / len(observed_pairs) * 100.0, 2) if observed_pairs else None,
                "status": "measured_on_observed_outcomes" if observed_pairs else "pending_real_outcomes",
            }

            return {
                "total_predictions_logged": total_preds,
                "recent_sample_size": len(logs),
                "avg_latency_ms": avg_latency,
                "p95_latency_ms": p95_latency,
                "avg_missing_features": round(float(np.mean(missing_rates)), 2) if missing_rates else 0.0,
                "model_usage": model_usage,
                "checkpoint_usage": checkpoint_usage,
                "predicted_risk_distribution": risk_dist,
                "predicted_class_distribution": class_dist,
                "observed_outcome_tracking": observed_eval,
                "recent_audit_events": audits_list,
            }

    def compute_dataset_drift(self) -> Dict[str, Any]:
        """Compare active exploration/uploaded dataset against immutable UCI benchmark via z-shift."""
        if not dataset_service.is_custom_upload:
            return {"drift_detected": False, "status": "benchmark_active", "feature_shifts": []}

        bench_df = dataset_service.get_benchmark_dataframe()
        cur_df = dataset_service.get_dataframe()
        shifts: List[Dict[str, Any]] = []
        for col in DEFAULT_CLUSTERING_FEATURES:
            if col in bench_df.columns and col in cur_df.columns:
                b_mean = float(bench_df[col].mean())
                b_std = float(bench_df[col].std()) or 1.0
                c_mean = float(cur_df[col].mean())
                z_shift = round(abs(c_mean - b_mean) / b_std, 3)
                shifts.append({
                    "feature": col,
                    "benchmark_mean": round(b_mean, 2),
                    "current_mean": round(c_mean, 2),
                    "z_shift": z_shift,
                    "drift_flag": z_shift > 0.5,
                })
        return {
            "drift_detected": any(s["drift_flag"] for s in shifts),
            "status": "custom_cohort_compared",
            "feature_shifts": shifts,
        }


monitoring_service = MonitoringService()
