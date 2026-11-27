"""
Production Multi-Stage Inference Engine.
Supports checkpoint-specific predictions (admission, semester_1, semester_2),
calibrated dropout probability scoring, local XAI explanations, batch CSV inference,
multi-model student comparisons, and constraint-validated What-If scenario analysis.
"""

from __future__ import annotations

import datetime
import json
import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.config import DEFAULT_DATASET_PATH
from backend.database import get_db_session
from backend.db_models import PredictionLog, Student
from backend.services.explainability_service import explainability_service
from backend.services.kstar_service import kstar_service
from backend.services.registry_service import registry_service
from src.schema import (
    CHECKPOINT_ADMISSION,
    CHECKPOINT_LABELS,
    CHECKPOINT_SEM1,
    CHECKPOINT_SEM2,
    CHECKPOINTS,
    TARGET_CLASSES,
    get_features_for_checkpoint,
    get_nominal_features,
    get_binary_features,
    normalize_dataframe_columns,
    validate_student_payload,
)

logger = logging.getLogger(__name__)


class InferenceService:
    def __init__(self):
        self._cohort_baseline: Optional[Dict[str, Any]] = None
        self._recent_memory_fallback: List[Dict[str, Any]] = []

    def _get_cohort_baseline(self) -> Dict[str, Any]:
        """Compute cohort median (numeric) and mode (categorical/binary) once from benchmark dataset."""
        if self._cohort_baseline is not None:
            return self._cohort_baseline

        df = normalize_dataframe_columns(pd.read_csv(DEFAULT_DATASET_PATH, sep=";"))
        nom_bin = set(get_nominal_features(CHECKPOINT_SEM2) + get_binary_features(CHECKPOINT_SEM2))
        baseline = {}
        for col in get_features_for_checkpoint(CHECKPOINT_SEM2):
            if col in nom_bin:
                baseline[col] = int(df[col].mode().iloc[0])
            else:
                baseline[col] = round(float(df[col].median()), 3)
        self._cohort_baseline = baseline
        return baseline

    def _compute_risk_tier(self, dropout_prob_pct: float) -> str:
        thresholds = registry_service.thresholds
        prob = dropout_prob_pct / 100.0
        if prob >= thresholds["high_risk"]:
            return "High"
        if prob >= thresholds["moderate_risk"]:
            return "Moderate"
        return "Low"

    def _compute_performance_level(
        self,
        cleaned: Dict[str, Any],
        pred_class: str,
        dropout_prob_pct: float,
        checkpoint: str,
    ) -> str:
        if checkpoint == CHECKPOINT_ADMISSION:
            adm = cleaned.get("Admission grade")
            if pred_class == "Dropout" or dropout_prob_pct >= 50.0:
                return "At Risk"
            if pred_class == "Graduate" and dropout_prob_pct < 30.0 and (adm is None or adm >= 125.0):
                return "Good"
            return "Average"

        if checkpoint == CHECKPOINT_SEM1:
            app1 = cleaned.get("Curricular units 1st sem (approved)")
            grd1 = cleaned.get("Curricular units 1st sem (grade)")
            if pred_class == "Dropout" or dropout_prob_pct >= 50.0 or (app1 is not None and app1 <= 2):
                return "At Risk"
            if pred_class == "Graduate" and dropout_prob_pct < 30.0 and (app1 is None or app1 >= 5) and (grd1 is None or grd1 >= 12.0):
                return "Good"
            return "Average"

        app2 = cleaned.get("Curricular units 2nd sem (approved)")
        grd2 = cleaned.get("Curricular units 2nd sem (grade)")
        if pred_class == "Dropout" or dropout_prob_pct >= 50.0 or (app2 is not None and app2 <= 2):
            return "At Risk"
        if pred_class == "Graduate" and dropout_prob_pct < 30.0 and (app2 is None or app2 >= 5) and (grd2 is None or grd2 >= 12.0):
            return "Good"
        return "Average"

    def _generate_recommendations(
        self,
        cleaned: Dict[str, Any],
        checkpoint: str,
        risk_level: str,
        missing_features: List[str],
    ) -> Dict[str, List[str]]:
        risk_factors: List[str] = []
        study_rec: List[str] = []
        attendance_rec: List[str] = []
        action_rec: List[str] = []

        tuition = cleaned.get("Tuition fees up to date")
        debtor = cleaned.get("Debtor")
        scholarship = cleaned.get("Scholarship holder")
        adm_grade = cleaned.get("Admission grade")

        if tuition == 0 or debtor == 1:
            risk_factors.append("Financial strain indicator: unpaid tuition or active institutional debt.")
            action_rec.append(
                "Financial Welfare Referral: Connect student with Financial Aid / Bursar Office for installment plans or hardship grants."
            )

        if scholarship == 1 and risk_level in ("High", "Moderate"):
            action_rec.append(
                "Scholarship Retention Review: Confirm minimum credit requirements for scholarship renewal with financial coordinator."
            )

        if checkpoint == CHECKPOINT_ADMISSION:
            if adm_grade is not None and adm_grade < 115.0:
                risk_factors.append(f"Lower entry preparation score (Admission Grade: {adm_grade}/200).")
                study_rec.append("Recommend early transition workshop / quantitative foundation bootcamp in Week 1-3.")
            else:
                study_rec.append("Enroll student in first-year orientation mentoring and peer cohort study groups.")
            attendance_rec.append("Monitor early Week 1-4 attendance and LMS onboarding participation.")
        else:
            sem_key = "1st sem" if checkpoint == CHECKPOINT_SEM1 else "2nd sem"
            enr = cleaned.get(f"Curricular units {sem_key} (enrolled)")
            app = cleaned.get(f"Curricular units {sem_key} (approved)")
            evl = cleaned.get(f"Curricular units {sem_key} (evaluations)")
            grd = cleaned.get(f"Curricular units {sem_key} (grade)")
            wo = cleaned.get(f"Curricular units {sem_key} (without evaluations)")

            if app is not None and app <= 2:
                risk_factors.append(f"Critically low course completion in {sem_key} ({int(app)} approved units).")
                study_rec.append("Schedule 1-on-1 academic coaching and review optimal semester credit load pacing.")
            elif app is not None and enr is not None and enr > 0 and (app / enr) < 0.6:
                risk_factors.append(f"Pass ratio below 60% in {sem_key} ({int(app)}/{int(enr)} units approved).")
                study_rec.append("Assign targeted subject tutoring for unapproved core curriculum units.")

            if grd is not None and 0 < grd < 10.5:
                risk_factors.append(f"Semester grade average near or below passing threshold ({round(float(grd), 2)}/20).")
                study_rec.append("Enroll in weekly departmental study groups and faculty office-hour check-ins.")

            if wo is not None and wo > 0:
                risk_factors.append(f"Missed assessment participation ({int(wo)} enrolled units without evaluations).")
                attendance_rec.append("Assess barriers to exam attendance (health, scheduling, employment) and establish exam readiness plan.")
            elif enr is not None and evl is not None and evl < enr:
                attendance_rec.append("Follow up on partial assessment participation to prevent administrative de-registration.")

        if not study_rec:
            study_rec.append("Maintain current academic momentum and plan upcoming semester course prerequisites.")
        if not attendance_rec:
            attendance_rec.append("Assessment participation appears consistent; continue scheduled lab and lecture checkpoints.")

        if risk_level == "High":
            action_rec.insert(0, "Priority Advisor Checkpoint: Schedule supportive 1-on-1 consultation within 7 business days.")
        elif risk_level == "Moderate":
            action_rec.append("Advisory Check-In: Schedule mid-term progress check-in within 14 days.")
        else:
            action_rec.append("Routine Academic Check-In: Standard semester advising milestone.")

        if missing_features:
            risk_factors.append(
                f"Data completeness note: {len(missing_features)} attribute(s) were not provided and imputed from cohort priors."
            )

        if not risk_factors:
            risk_factors.append("No major acute risk indicators flagged in provided academic and financial fields.")

        return {
            "risk_factors": risk_factors,
            "study_recommendations": study_rec,
            "attendance_recommendations": attendance_rec,
            "assignment_recommendations": action_rec,
        }

    @staticmethod
    def _check_abstention_reason(
        cleaned: Dict[str, Any],
        checkpoint: str,
        missing_features: List[str],
        features_order: List[str],
    ) -> Optional[str]:
        """Return explicit abstention reason when data is too sparse or lacks target-semester inputs."""
        missing_ratio = len(missing_features) / max(1, len(features_order))
        if missing_ratio > 0.85:
            return (
                f"Over 85% of '{checkpoint}' attributes ({len(missing_features)}/{len(features_order)}) are missing. "
                "Predictions under extreme sparsity are unreliable."
            )
        if checkpoint == CHECKPOINT_SEM1 and all(
            cleaned.get(f"Curricular units 1st sem ({k})") is None for k in ("enrolled", "approved", "grade")
        ):
            return (
                "No 1st-semester academic records (enrolled, approved, grade) were provided for Stage B. "
                "Abstaining to avoid fabricating semester outcomes; switch to Stage A (Admission) checkpoint."
            )
        if checkpoint == CHECKPOINT_SEM2 and all(
            cleaned.get(f"Curricular units 2nd sem ({k})") is None for k in ("enrolled", "approved", "grade")
        ):
            return (
                "No 2nd-semester academic records (enrolled, approved, grade) were provided for Stage C. "
                "Abstaining to avoid fabricating semester outcomes; switch to Stage A or Stage B checkpoint."
            )
        return None

    def _resolve_model_key(self, checkpoint: str, model_choice: Optional[str]) -> str:
        choice = (model_choice or "auto").strip().lower()
        if choice in ("auto", "recommended", "best", ""):
            return registry_service.get_active_model_key(checkpoint)
        if choice in ("k-star", "kstar"):
            return "kstar"
        return choice

    def predict_single(
        self,
        feature_dict: Dict[str, Any],
        checkpoint: str = CHECKPOINT_SEM2,
        model_choice: str = "auto",
        student_id: Optional[int] = None,
        save_to_history: bool = True,
        actor: str = "system",
        include_explanation: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if checkpoint not in CHECKPOINTS:
            return {"success": False, "error": f"Invalid checkpoint '{checkpoint}'.", "status_code": 400}

        cleaned, errors, warnings, missing_features = validate_student_payload(
            feature_dict, checkpoint=checkpoint, require_minimum_features=3
        )
        if errors:
            return {
                "success": False,
                "error": "Input validation failed.",
                "validation_errors": errors,
                "warnings": warnings,
                "status_code": 422,
            }

        resolved_key = self._resolve_model_key(checkpoint, model_choice)
        features_order = get_features_for_checkpoint(checkpoint)
        abstention_reason = self._check_abstention_reason(cleaned, checkpoint, missing_features, features_order)

        if abstention_reason:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "success": True,
                "status": "abstained",
                "abstained": True,
                "abstention_reason": abstention_reason,
                "checkpoint": checkpoint,
                "checkpoint_label": CHECKPOINT_LABELS[checkpoint],
                "model_key": resolved_key,
                "model_used": resolved_key,
                "model_version": "2.0.0",
                "predicted_class": "Abstained",
                "probabilities": {"Dropout": 0.0, "Enrolled": 0.0, "Graduate": 0.0},
                "dropout_probability": 0.0,
                "risk_level": "Abstained",
                "dropout_risk": "Abstained",
                "performance_level": "Insufficient Data",
                "uncertainty_level": "High Uncertainty — Prediction Abstained",
                "missing_features_count": len(missing_features),
                "missing_features": missing_features,
                "warnings": warnings,
                "explanation": None,
                "recommendations": {
                    "risk_factors": [abstention_reason],
                    "study_recommendations": ["Collect missing semester progression attributes before generating academic projections."],
                    "attendance_recommendations": ["Verify student enrollment registration records."],
                    "assignment_recommendations": ["Use Stage A (Admission) checkpoint if semester grades are not yet available."],
                },
                "latency_ms": latency_ms,
                "educational_disclaimer": (
                    "Model abstained due to insufficient checkpoint data. Never extrapolate fabricated metrics."
                ),
            }

        row_for_df = {col: (np.nan if cleaned[col] is None else cleaned[col]) for col in features_order}
        X_df = pd.DataFrame([row_for_df], columns=features_order)

        explanation = None
        model_version = "2.0.0"

        if resolved_key == "kstar":
            kstar_res = kstar_service.predict(cleaned, checkpoint=checkpoint)
            if not kstar_res.get("success"):
                return {**kstar_res, "status_code": 503}
            pred_class = kstar_res["predicted_class"]
            probs = kstar_res["probabilities"]
            model_display = "K-Star (K*)"
            calibrated_dropout_pct = float(probs.get("Dropout", 0.0))
            calibration_note = "Uncalibrated Weka K* entropy-distance class distribution."
        else:
            try:
                pipe = registry_service.load_verified_pipeline(checkpoint, resolved_key)
            except Exception as e:
                return {"success": False, "error": f"Failed to load model '{resolved_key}': {str(e)}", "status_code": 404}

            classes = list(getattr(pipe, "classes_", TARGET_CLASSES))
            pred_class = str(pipe.predict(X_df)[0])
            if hasattr(pipe, "predict_proba"):
                proba_arr = pipe.predict_proba(X_df)[0]
                probs = {str(cls): round(float(proba_arr[i]) * 100.0, 2) for i, cls in enumerate(classes)}
            else:
                probs = {cls: (100.0 if cls == pred_class else 0.0) for cls in TARGET_CLASSES}

            # Dedicated calibrated binary dropout risk probability
            try:
                risk_pipe = registry_service.load_verified_pipeline(checkpoint, "dropout_risk_calibrated")
                calibrated_dropout_pct = round(float(risk_pipe.predict_proba(X_df)[0, 1]) * 100.0, 2)
                calibration_note = "Calibrated using 5-fold sigmoid Platt scaling against historical Dropout outcomes."
            except Exception:
                calibrated_dropout_pct = float(probs.get("Dropout", 0.0))
                calibration_note = "Derived directly from multiclass model probabilities."

            manifest = registry_service.get_manifest()
            reg_entry = manifest.get("models", {}).get(f"{checkpoint}:{resolved_key}", {})
            model_display = reg_entry.get("model_name", resolved_key.replace("_", " ").title())
            model_version = reg_entry.get("version", "2.0.0")

            if include_explanation and hasattr(pipe, "predict_proba"):
                explanation = explainability_service.compute_local_explanation(
                    pipe,
                    X_df,
                    self._get_cohort_baseline(),
                    checkpoint=checkpoint,
                    missing_features=missing_features,
                )

        # Uncertainty assessment
        missing_ratio = len(missing_features) / max(1, len(features_order))
        max_prob = max(probs.values()) if probs else 0.0
        if missing_ratio > 0.50:
            uncertainty_level = "High Uncertainty (>50% checkpoint attributes missing)"
        elif max_prob < 55.0 or missing_ratio > 0.20:
            uncertainty_level = "Moderate Uncertainty (borderline case or partial data)"
        else:
            uncertainty_level = "Low Uncertainty"

        risk_level = self._compute_risk_tier(calibrated_dropout_pct)
        performance_level = self._compute_performance_level(cleaned, pred_class, calibrated_dropout_pct, checkpoint)
        recommendations = self._generate_recommendations(cleaned, checkpoint, risk_level, missing_features)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Persist to SQLite audit log if requested
        log_id = None
        if save_to_history:
            try:
                with get_db_session() as db:
                    log = PredictionLog(
                        student_id=student_id,
                        checkpoint=checkpoint,
                        model_key=resolved_key,
                        model_version=model_version,
                        predicted_class=pred_class,
                        probabilities_json=json.dumps(probs),
                        dropout_probability=calibrated_dropout_pct,
                        risk_level=risk_level,
                        performance_level=performance_level,
                        missing_features_count=len(missing_features),
                        explanation_json=json.dumps(explanation) if explanation else None,
                        latency_ms=latency_ms,
                        actor_username=actor,
                        is_batch=False,
                    )
                    db.add(log)
                    db.flush()
                    log_id = log.id

                    if student_id is not None:
                        stu = db.get(Student, student_id)
                        if stu:
                            stu.latest_risk_level = risk_level
                            stu.latest_dropout_prob = calibrated_dropout_pct
                            stu.current_checkpoint = checkpoint
            except Exception as e:
                logger.warning("Could not persist prediction log to DB: %s", e)

        record = {
            "id": log_id or (len(self._recent_memory_fallback) + 1),
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "abstained": False,
            "abstention_reason": None,
            "checkpoint": checkpoint,
            "checkpoint_label": CHECKPOINT_LABELS[checkpoint],
            "model_key": resolved_key,
            "model_used": model_display,
            "model_version": model_version,
            "predicted_class": pred_class,
            "probabilities": probs,
            "dropout_probability": calibrated_dropout_pct,
            "calibration_note": calibration_note,
            "risk_level": risk_level,
            "dropout_risk": "High" if risk_level == "High" else ("Moderate" if risk_level == "Moderate" else "Low"),
            "performance_level": performance_level,
            "uncertainty_level": uncertainty_level,
            "missing_features_count": len(missing_features),
            "missing_features": missing_features,
            "warnings": warnings,
            "thresholds_applied": dict(registry_service.thresholds),
            "explanation": explanation,
            "recommendations": recommendations,
            "latency_ms": latency_ms,
            "student_profile": {
                "admission_grade": cleaned.get("Admission grade"),
                "age": cleaned.get("Age at enrollment"),
                "sem1_approved": cleaned.get("Curricular units 1st sem (approved)"),
                "sem2_approved": cleaned.get("Curricular units 2nd sem (approved)"),
            },
            "educational_disclaimer": (
                "Advisory educational decision-support output only. Must be reviewed by a qualified advisor "
                "and must never trigger automated punitive, admission, or financial aid decisions."
            ),
        }

        if save_to_history:
            self._recent_memory_fallback.insert(0, record)
            self._recent_memory_fallback = self._recent_memory_fallback[:20]

        return {"success": True, "status": "predicted", **record}

    def predict_batch(
        self,
        df: pd.DataFrame,
        checkpoint: str = CHECKPOINT_SEM2,
        model_choice: str = "auto",
        actor: str = "system",
    ) -> Dict[str, Any]:
        if checkpoint not in CHECKPOINTS:
            raise ValueError(f"Invalid checkpoint '{checkpoint}'.")

        df = normalize_dataframe_columns(df)
        resolved_key = self._resolve_model_key(checkpoint, model_choice)
        if resolved_key == "kstar":
            raise ValueError("Batch CSV prediction uses fast vectorized Python pipelines; select an active Python model or 'auto'.")

        pipe = registry_service.load_verified_pipeline(checkpoint, resolved_key)
        risk_pipe = registry_service.load_verified_pipeline(checkpoint, "dropout_risk_calibrated")
        features_order = get_features_for_checkpoint(checkpoint)

        valid_rows = []
        valid_indices = []
        row_errors = []
        predictions = []
        risk_counts = {"High": 0, "Moderate": 0, "Low": 0, "Abstained": 0}
        class_counts = {c: 0 for c in TARGET_CLASSES}

        for idx, row in df.iterrows():
            row_dict = row.to_dict()
            cleaned, errs, warns, missing = validate_student_payload(row_dict, checkpoint=checkpoint, require_minimum_features=3)
            if errs:
                row_errors.append({"row_index": int(idx), "errors": errs})
                continue

            ident = str(row_dict.get("student_code") or row_dict.get("id") or f"Row-{int(idx) + 1}")
            abstain_reason = self._check_abstention_reason(cleaned, checkpoint, missing, features_order)
            if abstain_reason:
                risk_counts["Abstained"] += 1
                predictions.append({
                    "row_index": int(idx),
                    "identifier": ident,
                    "predicted_class": "Abstained",
                    "abstained": True,
                    "abstention_reason": abstain_reason,
                    "dropout_probability": 0.0,
                    "risk_level": "Abstained",
                    "probabilities": {"Dropout": 0.0, "Enrolled": 0.0, "Graduate": 0.0},
                    "missing_features_count": len(missing),
                    "warnings": warns,
                })
            else:
                valid_indices.append(int(idx))
                valid_rows.append({
                    "cleaned": {col: (np.nan if cleaned[col] is None else cleaned[col]) for col in features_order},
                    "missing_count": len(missing),
                    "warnings": warns,
                    "identifier": ident,
                })

        if valid_rows:
            X_batch = pd.DataFrame([r["cleaned"] for r in valid_rows], columns=features_order)
            preds = pipe.predict(X_batch)
            probas = pipe.predict_proba(X_batch)
            risk_probs = risk_pipe.predict_proba(X_batch)[:, 1]
            classes = list(getattr(pipe, "classes_", TARGET_CLASSES))

            for i, meta in enumerate(valid_rows):
                p_cls = str(preds[i])
                d_prob = round(float(risk_probs[i]) * 100.0, 2)
                r_tier = self._compute_risk_tier(d_prob)
                risk_counts[r_tier] = risk_counts.get(r_tier, 0) + 1
                class_counts[p_cls] = class_counts.get(p_cls, 0) + 1

                prob_map = {str(c): round(float(probas[i, j]) * 100.0, 2) for j, c in enumerate(classes)}
                predictions.append({
                    "row_index": valid_indices[i],
                    "identifier": meta["identifier"],
                    "predicted_class": p_cls,
                    "abstained": False,
                    "abstention_reason": None,
                    "dropout_probability": d_prob,
                    "risk_level": r_tier,
                    "probabilities": prob_map,
                    "missing_features_count": meta["missing_count"],
                    "warnings": meta["warnings"],
                })

        predictions.sort(key=lambda item: item["row_index"])

        return {
            "success": True,
            "checkpoint": checkpoint,
            "model_key": resolved_key,
            "total_rows": int(len(df)),
            "valid_rows": len(valid_rows) + risk_counts["Abstained"],
            "invalid_rows": len(row_errors),
            "risk_summary": risk_counts,
            "class_summary": class_counts,
            "row_errors": row_errors[:50],
            "predictions": predictions,
        }

    def compare_models_for_student(self, feature_dict: Dict[str, Any], checkpoint: str = CHECKPOINT_SEM2) -> Dict[str, Any]:
        candidates = ["hist_gradient_boosting", "stacking_ensemble", "random_forest", "logistic_regression", "decision_tree", "kstar"]
        results = []
        for m_key in candidates:
            res = self.predict_single(
                feature_dict,
                checkpoint=checkpoint,
                model_choice=m_key,
                save_to_history=False,
                include_explanation=False,
            )
            if res.get("success"):
                results.append({
                    "model_key": res["model_key"],
                    "model_used": res["model_used"],
                    "predicted_class": res["predicted_class"],
                    "dropout_probability": res["dropout_probability"],
                    "risk_level": res["risk_level"],
                    "probabilities": res["probabilities"],
                    "latency_ms": res["latency_ms"],
                })
        return {"success": True, "checkpoint": checkpoint, "comparisons": results}

    def run_what_if(
        self,
        baseline_features: Dict[str, Any],
        modified_features: Dict[str, Any],
        checkpoint: str = CHECKPOINT_SEM2,
        model_choice: str = "auto",
    ) -> Dict[str, Any]:
        base_res = self.predict_single(
            baseline_features,
            checkpoint=checkpoint,
            model_choice=model_choice,
            save_to_history=False,
            include_explanation=False,
        )
        if not base_res.get("success"):
            return {"success": False, "stage": "baseline", **base_res}

        merged_scenario = {**baseline_features, **modified_features}
        scen_res = self.predict_single(
            merged_scenario,
            checkpoint=checkpoint,
            model_choice=model_choice,
            save_to_history=False,
            include_explanation=True,
        )
        if not scen_res.get("success"):
            return {"success": False, "stage": "scenario", **scen_res}

        changed_fields = []
        for k in get_features_for_checkpoint(checkpoint):
            b_val = baseline_features.get(k)
            s_val = merged_scenario.get(k)
            if b_val != s_val:
                changed_fields.append({"feature": k, "baseline": b_val, "modified": s_val})

        delta_dropout = round(scen_res["dropout_probability"] - base_res["dropout_probability"], 2)
        return {
            "success": True,
            "checkpoint": checkpoint,
            "model_used": scen_res["model_used"],
            "changed_fields": changed_fields,
            "baseline": {
                "predicted_class": base_res["predicted_class"],
                "dropout_probability": base_res["dropout_probability"],
                "risk_level": base_res["risk_level"],
                "probabilities": base_res["probabilities"],
            },
            "scenario": {
                "predicted_class": scen_res["predicted_class"],
                "dropout_probability": scen_res["dropout_probability"],
                "risk_level": scen_res["risk_level"],
                "probabilities": scen_res["probabilities"],
                "explanation": scen_res["explanation"],
            },
            "dropout_probability_delta": delta_dropout,
            "causal_caution": (
                "Counterfactual simulation reflects model sensitivity to modified inputs under historical correlations; "
                "it does not prove causal outcomes."
            ),
        }

    def get_recent_predictions(self, limit: int = 20) -> List[Dict[str, Any]]:
        try:
            with get_db_session() as db:
                rows = (
                    db.query(PredictionLog)
                    .order_by(PredictionLog.created_at.desc())
                    .limit(limit)
                    .all()
                )
                if rows:
                    out = []
                    for r in rows:
                        out.append({
                            "id": r.id,
                            "timestamp": r.created_at.strftime("%Y-%m-%d %H:%M:%S") if r.created_at else "",
                            "checkpoint": r.checkpoint,
                            "model_used": r.model_key,
                            "predicted_class": r.predicted_class,
                            "probabilities": json.loads(r.probabilities_json),
                            "dropout_probability": r.dropout_probability,
                            "risk_level": r.risk_level,
                            "performance_level": r.performance_level,
                            "latency_ms": r.latency_ms,
                            "student_profile": {},
                        })
                    return out
        except Exception:
            pass
        return self._recent_memory_fallback[:limit]


inference_service = InferenceService()
