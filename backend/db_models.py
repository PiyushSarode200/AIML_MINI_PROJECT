"""
Relational Database Schema for Student Success Intelligence & Early Warning System.
Supports users, roles, demonstration student cohorts, academic checkpoints,
prediction audit logs, advisor interventions, and system audit trails.
"""

from __future__ import annotations

import datetime
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="advisor")  # admin | advisor
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    interventions: Mapped[list["Intervention"]] = relationship(back_populates="advisor")


class Student(Base):
    __tablename__ = "students"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_code: Mapped[str] = mapped_column(String(48), unique=True, nullable=False, index=True)
    display_label: Mapped[str] = mapped_column(String(120), nullable=False)
    department: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    course_code: Mapped[int] = mapped_column(Integer, nullable=False)
    admission_grade: Mapped[float] = mapped_column(Float, nullable=False)
    age_at_enrollment: Mapped[int] = mapped_column(Integer, nullable=False)
    scholarship_holder: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    tuition_up_to_date: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    debtor: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    current_checkpoint: Mapped[str] = mapped_column(String(32), nullable=False, default="semester_2")
    latest_risk_level: Mapped[str] = mapped_column(String(32), nullable=False, default="Unassessed", index=True)
    latest_dropout_prob: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    academic_records: Mapped[list["AcademicRecord"]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )
    predictions: Mapped[list["PredictionLog"]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )
    interventions: Mapped[list["Intervention"]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )


class AcademicRecord(Base):
    __tablename__ = "academic_records"
    __table_args__ = (Index("ix_acad_student_cp", "student_id", "checkpoint"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), nullable=False)
    checkpoint: Mapped[str] = mapped_column(String(32), nullable=False)
    features_json: Mapped[str] = mapped_column(Text, nullable=False)
    observed_outcome: Mapped[str | None] = mapped_column(String(32), nullable=True)
    recorded_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    student: Mapped["Student"] = relationship(back_populates="academic_records")


class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    __table_args__ = (Index("ix_pred_created_at", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[int | None] = mapped_column(ForeignKey("students.id", ondelete="SET NULL"), nullable=True, index=True)
    checkpoint: Mapped[str] = mapped_column(String(32), nullable=False)
    model_key: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False, default="2.0.0")
    predicted_class: Mapped[str] = mapped_column(String(32), nullable=False)
    probabilities_json: Mapped[str] = mapped_column(Text, nullable=False)
    dropout_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False)
    performance_level: Mapped[str] = mapped_column(String(32), nullable=False)
    missing_features_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    explanation_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    actor_username: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    is_batch: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    student: Mapped["Student | None"] = relationship(back_populates="predictions")


class Intervention(Base):
    __tablename__ = "interventions"
    __table_args__ = (Index("ix_interv_student_status", "student_id", "intervention_status"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), nullable=False)
    prediction_id: Mapped[int | None] = mapped_column(ForeignKey("prediction_logs.id", ondelete="SET NULL"), nullable=True)
    advisor_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    advisor_review_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending_review"
    )  # pending_review | confirmed | dismissed
    intervention_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="planned"
    )  # planned | in_progress | completed | closed
    category: Mapped[str] = mapped_column(String(64), nullable=False, default="academic")
    action_plan: Mapped[str] = mapped_column(Text, nullable=False)
    advisor_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    follow_up_date: Mapped[str | None] = mapped_column(String(32), nullable=True)
    observed_outcome: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    student: Mapped["Student"] = relationship(back_populates="interventions")
    advisor: Mapped["User | None"] = relationship(back_populates="interventions")


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    actor_username: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(80), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
