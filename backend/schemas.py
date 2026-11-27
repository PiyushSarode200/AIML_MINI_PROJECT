"""
Pydantic v2 Request & Response Validation Schemas.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator

from src.schema import CHECKPOINTS


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class PredictionRequest(BaseModel):
    checkpoint: str = Field(default="semester_2")
    model: str = Field(default="auto")
    features: Dict[str, Any] = Field(..., min_length=1)
    student_id: Optional[int] = None
    save_to_history: bool = True

    @field_validator("checkpoint")
    @classmethod
    def check_checkpoint(cls, v: str) -> str:
        val = (v or "semester_2").strip().lower()
        if val not in CHECKPOINTS:
            raise ValueError(f"Invalid checkpoint '{v}'. Must be one of {CHECKPOINTS}.")
        return val


class WhatIfRequest(BaseModel):
    checkpoint: str = Field(default="semester_2")
    model: str = Field(default="auto")
    baseline_features: Dict[str, Any] = Field(..., min_length=1)
    modified_features: Dict[str, Any] = Field(..., min_length=1)

    @field_validator("checkpoint")
    @classmethod
    def check_checkpoint(cls, v: str) -> str:
        val = (v or "semester_2").strip().lower()
        if val not in CHECKPOINTS:
            raise ValueError(f"Invalid checkpoint '{v}'. Must be one of {CHECKPOINTS}.")
        return val


class StudentCreateRequest(BaseModel):
    student_code: str = Field(..., min_length=3, max_length=48)
    display_label: str = Field(..., min_length=2, max_length=120)
    department: str = Field(default="General", min_length=2, max_length=120)
    course_code: int = Field(default=9119, ge=1)
    admission_grade: float = Field(..., ge=0.0, le=200.0)
    age_at_enrollment: int = Field(..., ge=15, le=90)
    scholarship_holder: bool = False
    tuition_up_to_date: bool = True
    debtor: bool = False
    checkpoint: str = Field(default="semester_2")
    features: Dict[str, Any] = Field(default_factory=dict)
    is_demo: bool = True


class InterventionCreateRequest(BaseModel):
    student_id: int = Field(..., ge=1)
    prediction_id: Optional[int] = None
    category: str = Field(default="academic")
    action_plan: str = Field(..., min_length=5, max_length=4000)
    advisor_notes: Optional[str] = Field(default=None, max_length=4000)
    follow_up_date: Optional[str] = Field(default=None, max_length=32)

    @field_validator("category")
    @classmethod
    def check_category(cls, v: str) -> str:
        allowed = {"academic", "financial", "counseling", "multi_domain"}
        if v not in allowed:
            raise ValueError(f"Category must be one of {sorted(allowed)}.")
        return v


class InterventionUpdateRequest(BaseModel):
    advisor_review_status: Optional[str] = None
    intervention_status: Optional[str] = None
    advisor_notes: Optional[str] = Field(default=None, max_length=4000)
    action_plan: Optional[str] = Field(default=None, min_length=5, max_length=4000)
    follow_up_date: Optional[str] = Field(default=None, max_length=32)
    observed_outcome: Optional[str] = None

    @field_validator("advisor_review_status")
    @classmethod
    def check_review_status(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in {"pending_review", "confirmed", "dismissed"}:
            raise ValueError("advisor_review_status must be pending_review, confirmed, or dismissed.")
        return v

    @field_validator("intervention_status")
    @classmethod
    def check_interv_status(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in {"planned", "in_progress", "completed", "closed"}:
            raise ValueError("intervention_status must be planned, in_progress, completed, or closed.")
        return v


class ModelPromoteRequest(BaseModel):
    checkpoint: str
    model_key: str
    reason: Optional[str] = Field(default="Admin promotion", max_length=500)

    @field_validator("checkpoint")
    @classmethod
    def check_cp(cls, v: str) -> str:
        if v not in CHECKPOINTS:
            raise ValueError(f"Checkpoint must be one of {CHECKPOINTS}.")
        return v


class ThresholdConfigRequest(BaseModel):
    moderate_risk: float = Field(..., gt=0.05, lt=0.90)
    high_risk: float = Field(..., gt=0.10, lt=0.95)

    @field_validator("high_risk")
    @classmethod
    def check_order(cls, v: float, info) -> float:
        mod = info.data.get("moderate_risk")
        if mod is not None and v <= mod:
            raise ValueError("high_risk threshold must be strictly greater than moderate_risk threshold.")
        return v


class StudentOutcomeRequest(BaseModel):
    observed_outcome: str

    @field_validator("observed_outcome")
    @classmethod
    def check_outcome(cls, v: str) -> str:
        allowed = {"Dropout", "Enrolled", "Graduate"}
        if v not in allowed:
            raise ValueError(f"observed_outcome must be one of {sorted(allowed)}.")
        return v


class ModelRollbackRequest(BaseModel):
    checkpoint: str
    reason: Optional[str] = Field(default="Admin rollback", max_length=500)

    @field_validator("checkpoint")
    @classmethod
    def check_rb_cp(cls, v: str) -> str:
        if v not in CHECKPOINTS:
            raise ValueError(f"Checkpoint must be one of {CHECKPOINTS}.")
        return v


class UserCreateRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=8, max_length=128)
    role: str = Field(default="advisor")

    @field_validator("role")
    @classmethod
    def check_role(cls, v: str) -> str:
        if v not in {"admin", "advisor"}:
            raise ValueError("role must be 'admin' or 'advisor'.")
        return v


class UserStatusRequest(BaseModel):
    is_active: bool

