"""
Student Cohort Management & Academic Intervention Workflow Service.
Explicitly labels all seeded demonstration records (is_demo=True) and never
attempts re-identification from anonymous UCI benchmark records.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.config import DEFAULT_DATASET_PATH
from backend.database import get_db_session
from backend.db_models import AcademicRecord, AuditEvent, Intervention, PredictionLog, Student
from backend.services.inference_service import inference_service
from src.schema import COURSE_CODE_MAP, EXPECTED_FEATURES, normalize_dataframe_columns

logger = logging.getLogger(__name__)


def seed_demo_students() -> None:
    """Seed 15 labeled demonstration student profiles across risk tiers for workflow demonstration."""
    with get_db_session() as db:
        if db.query(Student).count() > 0:
            return

        df = normalize_dataframe_columns(pd.read_csv(DEFAULT_DATASET_PATH, sep=";"))
        # Select representative demonstration rows across Dropout, Enrolled, Graduate
        selected_rows = []
        for target_cls, n_pick in [("Dropout", 6), ("Enrolled", 4), ("Graduate", 5)]:
            sub = df[df["Target"] == target_cls].head(n_pick)
            for _, r in sub.iterrows():
                selected_rows.append((target_cls, r))

        for idx, (orig_target, row) in enumerate(selected_rows, start=1):
            c_code = int(row["Course"])
            dept = COURSE_CODE_MAP.get(c_code, f"Program {c_code}")
            stu = Student(
                student_code=f"DEMO-STU-{idx:03d}",
                display_label=f"Demo Cohort Profile #{idx:03d}",
                department=dept,
                course_code=c_code,
                admission_grade=float(row["Admission grade"]),
                age_at_enrollment=int(row["Age at enrollment"]),
                scholarship_holder=bool(int(row["Scholarship holder"]) == 1),
                tuition_up_to_date=bool(int(row["Tuition fees up to date"]) == 1),
                debtor=bool(int(row["Debtor"]) == 1),
                current_checkpoint="semester_2",
                latest_risk_level="Unassessed",
                is_demo=True,
            )
            db.add(stu)
            db.flush()

            feat_dict = {col: float(row[col]) for col in EXPECTED_FEATURES}
            rec = AcademicRecord(
                student_id=stu.id,
                checkpoint="semester_2",
                features_json=json.dumps(feat_dict),
                observed_outcome=str(orig_target),
            )
            db.add(rec)


def evaluate_unassessed_demo_students() -> None:
    """Run initial checkpoint assessment on unassessed demo students once models are ready."""
    with get_db_session() as db:
        unassessed = db.query(Student).filter(Student.latest_risk_level == "Unassessed").all()
        items = []
        for s in unassessed:
            rec = (
                db.query(AcademicRecord)
                .filter(AcademicRecord.student_id == s.id)
                .order_by(AcademicRecord.recorded_at.desc())
                .first()
            )
            if rec:
                items.append((s.id, s.current_checkpoint, json.loads(rec.features_json)))

    for stu_id, cp, feats in items:
        res = inference_service.predict_single(
            feats,
            checkpoint=cp,
            model_choice="auto",
            student_id=stu_id,
            save_to_history=True,
            actor="initial_seed",
            include_explanation=False,
        )
        if res.get("success") and res.get("risk_level") == "High":
            with get_db_session() as db:
                if db.query(Intervention).filter(Intervention.student_id == stu_id).count() == 0:
                    plan = "; ".join(res["recommendations"]["study_recommendations"][:1] + res["recommendations"]["assignment_recommendations"][:1])
                    db.add(
                        Intervention(
                            student_id=stu_id,
                            prediction_id=res.get("id"),
                            advisor_review_status="pending_review",
                            intervention_status="planned",
                            category="multi_domain",
                            action_plan=plan,
                            advisor_notes="Auto-drafted advisory plan awaiting human advisor confirmation.",
                        )
                    )


class StudentService:
    def list_students(
        self,
        search: str = "",
        risk_level: str = "",
        department: str = "",
    ) -> List[Dict[str, Any]]:
        with get_db_session() as db:
            q = db.query(Student)
            if risk_level and risk_level.lower() != "all":
                q = q.filter(Student.latest_risk_level == risk_level)
            if department and department.lower() != "all":
                q = q.filter(Student.department == department)
            students = q.order_by(Student.latest_dropout_prob.desc().nullslast(), Student.id.asc()).all()

            results = []
            for s in students:
                if search:
                    term = search.lower()
                    if term not in s.student_code.lower() and term not in s.display_label.lower() and term not in s.department.lower():
                        continue
                open_interventions = (
                    db.query(Intervention)
                    .filter(Intervention.student_id == s.id, Intervention.intervention_status != "closed")
                    .count()
                )
                results.append({
                    "id": s.id,
                    "student_code": s.student_code,
                    "display_label": s.display_label,
                    "department": s.department,
                    "course_code": s.course_code,
                    "admission_grade": s.admission_grade,
                    "age_at_enrollment": s.age_at_enrollment,
                    "scholarship_holder": s.scholarship_holder,
                    "tuition_up_to_date": s.tuition_up_to_date,
                    "debtor": s.debtor,
                    "current_checkpoint": s.current_checkpoint,
                    "latest_risk_level": s.latest_risk_level,
                    "latest_dropout_prob": s.latest_dropout_prob,
                    "is_demo": s.is_demo,
                    "open_interventions": open_interventions,
                })
            return results

    def get_student_detail(self, student_id: int) -> Optional[Dict[str, Any]]:
        with get_db_session() as db:
            s = db.get(Student, student_id)
            if not s:
                return None
            records = (
                db.query(AcademicRecord)
                .filter(AcademicRecord.student_id == s.id)
                .order_by(AcademicRecord.recorded_at.desc())
                .all()
            )
            preds = (
                db.query(PredictionLog)
                .filter(PredictionLog.student_id == s.id)
                .order_by(PredictionLog.created_at.desc())
                .limit(10)
                .all()
            )
            intervs = (
                db.query(Intervention)
                .filter(Intervention.student_id == s.id)
                .order_by(Intervention.created_at.desc())
                .all()
            )
            return {
                "student": {
                    "id": s.id,
                    "student_code": s.student_code,
                    "display_label": s.display_label,
                    "department": s.department,
                    "course_code": s.course_code,
                    "admission_grade": s.admission_grade,
                    "age_at_enrollment": s.age_at_enrollment,
                    "scholarship_holder": s.scholarship_holder,
                    "tuition_up_to_date": s.tuition_up_to_date,
                    "debtor": s.debtor,
                    "current_checkpoint": s.current_checkpoint,
                    "latest_risk_level": s.latest_risk_level,
                    "latest_dropout_prob": s.latest_dropout_prob,
                    "is_demo": s.is_demo,
                },
                "academic_records": [
                    {
                        "id": r.id,
                        "checkpoint": r.checkpoint,
                        "features": json.loads(r.features_json),
                        "observed_outcome": r.observed_outcome,
                        "recorded_at": r.recorded_at.isoformat() if r.recorded_at else None,
                    }
                    for r in records
                ],
                "prediction_history": [
                    {
                        "id": p.id,
                        "checkpoint": p.checkpoint,
                        "model_key": p.model_key,
                        "model_version": p.model_version,
                        "predicted_class": p.predicted_class,
                        "probabilities": json.loads(p.probabilities_json),
                        "dropout_probability": p.dropout_probability,
                        "risk_level": p.risk_level,
                        "performance_level": p.performance_level,
                        "explanation": json.loads(p.explanation_json) if p.explanation_json else None,
                        "created_at": p.created_at.isoformat() if p.created_at else None,
                    }
                    for p in preds
                ],
                "interventions": [
                    {
                        "id": iv.id,
                        "prediction_id": iv.prediction_id,
                        "advisor_review_status": iv.advisor_review_status,
                        "intervention_status": iv.intervention_status,
                        "category": iv.category,
                        "action_plan": iv.action_plan,
                        "advisor_notes": iv.advisor_notes,
                        "follow_up_date": iv.follow_up_date,
                        "observed_outcome": iv.observed_outcome,
                        "created_at": iv.created_at.isoformat() if iv.created_at else None,
                        "updated_at": iv.updated_at.isoformat() if iv.updated_at else None,
                    }
                    for iv in intervs
                ],
            }

    def create_student(self, payload: Dict[str, Any], actor: str) -> Dict[str, Any]:
        with get_db_session() as db:
            if db.query(Student).filter(Student.student_code == payload["student_code"]).first():
                raise ValueError(f"Student code '{payload['student_code']}' already exists.")
            stu = Student(
                student_code=payload["student_code"],
                display_label=payload["display_label"],
                department=payload.get("department", "General"),
                course_code=payload.get("course_code", 9119),
                admission_grade=payload["admission_grade"],
                age_at_enrollment=payload["age_at_enrollment"],
                scholarship_holder=payload.get("scholarship_holder", False),
                tuition_up_to_date=payload.get("tuition_up_to_date", True),
                debtor=payload.get("debtor", False),
                current_checkpoint=payload.get("checkpoint", "semester_2"),
                is_demo=payload.get("is_demo", True),
            )
            db.add(stu)
            db.flush()

            if payload.get("features"):
                db.add(
                    AcademicRecord(
                        student_id=stu.id,
                        checkpoint=stu.current_checkpoint,
                        features_json=json.dumps(payload["features"]),
                    )
                )
            db.add(
                AuditEvent(
                    actor_username=actor,
                    action="create_student",
                    resource_type="student",
                    resource_id=str(stu.id),
                    details_json=json.dumps({"student_code": stu.student_code, "is_demo": stu.is_demo}),
                )
            )
            return {"id": stu.id, "student_code": stu.student_code, "display_label": stu.display_label}

    def list_interventions(self, status_filter: str = "") -> List[Dict[str, Any]]:
        with get_db_session() as db:
            q = db.query(Intervention)
            if status_filter and status_filter != "all":
                q = q.filter(Intervention.intervention_status == status_filter)
            rows = q.order_by(Intervention.updated_at.desc()).all()
            out = []
            for iv in rows:
                stu = iv.student
                out.append({
                    "id": iv.id,
                    "student_id": iv.student_id,
                    "student_code": stu.student_code if stu else None,
                    "student_label": stu.display_label if stu else None,
                    "department": stu.department if stu else None,
                    "latest_risk_level": stu.latest_risk_level if stu else None,
                    "latest_dropout_prob": stu.latest_dropout_prob if stu else None,
                    "advisor_review_status": iv.advisor_review_status,
                    "intervention_status": iv.intervention_status,
                    "category": iv.category,
                    "action_plan": iv.action_plan,
                    "advisor_notes": iv.advisor_notes,
                    "follow_up_date": iv.follow_up_date,
                    "observed_outcome": iv.observed_outcome,
                    "created_at": iv.created_at.isoformat() if iv.created_at else None,
                    "updated_at": iv.updated_at.isoformat() if iv.updated_at else None,
                })
            return out

    def create_intervention(self, data: Dict[str, Any], user: dict) -> Dict[str, Any]:
        with get_db_session() as db:
            stu = db.get(Student, data["student_id"])
            if not stu:
                raise ValueError("Student record not found.")
            iv = Intervention(
                student_id=data["student_id"],
                prediction_id=data.get("prediction_id"),
                advisor_id=user.get("sub"),
                advisor_review_status="confirmed",
                intervention_status="planned",
                category=data.get("category", "academic"),
                action_plan=data["action_plan"],
                advisor_notes=data.get("advisor_notes"),
                follow_up_date=data.get("follow_up_date"),
            )
            db.add(iv)
            db.flush()
            db.add(
                AuditEvent(
                    actor_username=user.get("username", "advisor"),
                    action="create_intervention",
                    resource_type="intervention",
                    resource_id=str(iv.id),
                    details_json=json.dumps({"student_id": data["student_id"], "category": iv.category}),
                )
            )
            return {"id": iv.id, "student_id": iv.student_id, "intervention_status": iv.intervention_status}

    def update_intervention(self, intervention_id: int, data: Dict[str, Any], user: dict) -> Optional[Dict[str, Any]]:
        with get_db_session() as db:
            iv = db.get(Intervention, intervention_id)
            if not iv:
                return None
            for field in [
                "advisor_review_status",
                "intervention_status",
                "advisor_notes",
                "action_plan",
                "follow_up_date",
                "observed_outcome",
            ]:
                if data.get(field) is not None:
                    setattr(iv, field, data[field])
            db.add(
                AuditEvent(
                    actor_username=user.get("username", "advisor"),
                    action="update_intervention",
                    resource_type="intervention",
                    resource_id=str(iv.id),
                    details_json=json.dumps({k: v for k, v in data.items() if v is not None}),
                )
            )
            return {
                "id": iv.id,
                "advisor_review_status": iv.advisor_review_status,
                "intervention_status": iv.intervention_status,
                "observed_outcome": iv.observed_outcome,
            }

    def record_observed_outcome(self, student_id: int, observed_outcome: str, actor: str) -> Optional[Dict[str, Any]]:
        with get_db_session() as db:
            stu = db.get(Student, student_id)
            if not stu:
                return None
            rec = (
                db.query(AcademicRecord)
                .filter(AcademicRecord.student_id == student_id)
                .order_by(AcademicRecord.recorded_at.desc())
                .first()
            )
            if rec:
                rec.observed_outcome = observed_outcome
            else:
                db.add(
                    AcademicRecord(
                        student_id=student_id,
                        checkpoint=stu.current_checkpoint,
                        features_json="{}",
                        observed_outcome=observed_outcome,
                    )
                )
            db.add(
                AuditEvent(
                    actor_username=actor,
                    action="record_observed_outcome",
                    resource_type="student",
                    resource_id=str(student_id),
                    details_json=json.dumps({"observed_outcome": observed_outcome}),
                )
            )
            return {"student_id": student_id, "observed_outcome": observed_outcome}

    def get_early_warning_summary(self) -> Dict[str, Any]:
        with get_db_session() as db:
            students = db.query(Student).all()
            total = len(students)
            risk_counts = {"High": 0, "Moderate": 0, "Low": 0, "Unassessed": 0}
            dept_risk: Dict[str, Dict[str, int]] = {}
            for s in students:
                risk_counts[s.latest_risk_level] = risk_counts.get(s.latest_risk_level, 0) + 1
                d = dept_risk.setdefault(s.department, {"total": 0, "high_risk": 0, "moderate_risk": 0})
                d["total"] += 1
                if s.latest_risk_level == "High":
                    d["high_risk"] += 1
                elif s.latest_risk_level == "Moderate":
                    d["moderate_risk"] += 1

            pending_reviews = db.query(Intervention).filter(Intervention.advisor_review_status == "pending_review").count()
            active_plans = db.query(Intervention).filter(Intervention.intervention_status.in_(["planned", "in_progress"])).count()
            completed_plans = db.query(Intervention).filter(Intervention.intervention_status == "completed").count()

            return {
                "is_demo_cohort": True,
                "cohort_note": "Demonstration cohort records initialized from verified UCI attribute distributions.",
                "total_students": total,
                "risk_distribution": risk_counts,
                "pending_advisor_reviews": pending_reviews,
                "active_interventions": active_plans,
                "completed_interventions": completed_plans,
                "department_breakdown": [
                    {"department": k, **v} for k, v in sorted(dept_risk.items(), key=lambda x: x[1]["high_risk"], reverse=True)
                ],
            }


student_service = StudentService()
