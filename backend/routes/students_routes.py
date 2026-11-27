"""Student Management, Early Warning Dashboard, and Academic Intervention Routes."""

from __future__ import annotations

from flask import Blueprint, g, jsonify, request
from pydantic import ValidationError

from backend.auth import require_role
from backend.schemas import (
    InterventionCreateRequest,
    InterventionUpdateRequest,
    StudentCreateRequest,
    StudentOutcomeRequest,
)
from backend.services.inference_service import inference_service
from backend.services.student_service import student_service

students_bp = Blueprint("students", __name__)


@students_bp.route("/students", methods=["GET"])
@require_role("admin", "advisor")
def list_students():
    search = request.args.get("search", "")
    risk_level = request.args.get("risk_level", "")
    department = request.args.get("department", "")
    rows = student_service.list_students(search=search, risk_level=risk_level, department=department)
    return jsonify({"success": True, "is_demo_cohort": True, "data": rows}), 200


@students_bp.route("/students", methods=["POST"])
@require_role("admin", "advisor")
def create_student():
    try:
        req = StudentCreateRequest(**(request.get_json(silent=True) or {}))
        created = student_service.create_student(req.model_dump(), actor=g.current_user.get("username", "advisor"))
        return jsonify({"success": True, "data": created}), 201
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid student record.", "details": ve.errors()}), 422
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 409


@students_bp.route("/students/<int:student_id>", methods=["GET"])
@require_role("admin", "advisor")
def get_student(student_id: int):
    detail = student_service.get_student_detail(student_id)
    if not detail:
        return jsonify({"success": False, "error": "Student record not found."}), 404
    return jsonify({"success": True, "data": detail}), 200


@students_bp.route("/students/<int:student_id>/predict", methods=["POST"])
@require_role("admin", "advisor")
def assess_student(student_id: int):
    detail = student_service.get_student_detail(student_id)
    if not detail:
        return jsonify({"success": False, "error": "Student record not found."}), 404
    records = detail.get("academic_records", [])
    if not records:
        return jsonify({"success": False, "error": "Student has no academic checkpoint records."}), 400

    body = request.get_json(silent=True) or {}
    checkpoint = body.get("checkpoint", detail["student"]["current_checkpoint"])
    model_choice = body.get("model", "auto")
    features = records[0]["features"]

    res = inference_service.predict_single(
        feature_dict=features,
        checkpoint=checkpoint,
        model_choice=model_choice,
        student_id=student_id,
        save_to_history=True,
        actor=g.current_user.get("username", "advisor"),
    )
    status_code = res.pop("status_code", 200 if res.get("success") else 400)
    return jsonify(res), status_code


@students_bp.route("/students/<int:student_id>/outcome", methods=["POST"])
@require_role("admin", "advisor")
def record_student_outcome(student_id: int):
    try:
        req = StudentOutcomeRequest(**(request.get_json(silent=True) or {}))
        updated = student_service.record_observed_outcome(
            student_id, req.observed_outcome, actor=g.current_user.get("username", "advisor")
        )
        if not updated:
            return jsonify({"success": False, "error": "Student record not found."}), 404
        return jsonify({"success": True, "data": updated}), 200
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid outcome payload.", "details": ve.errors()}), 422


@students_bp.route("/early-warning/summary", methods=["GET"])
@require_role("admin", "advisor")
def early_warning_summary():
    return jsonify({"success": True, "data": student_service.get_early_warning_summary()}), 200


@students_bp.route("/interventions", methods=["GET"])
@require_role("admin", "advisor")
def list_interventions():
    status_filter = request.args.get("status", "all")
    return jsonify({"success": True, "data": student_service.list_interventions(status_filter)}), 200


@students_bp.route("/interventions", methods=["POST"])
@require_role("admin", "advisor")
def create_intervention():
    try:
        req = InterventionCreateRequest(**(request.get_json(silent=True) or {}))
        created = student_service.create_intervention(req.model_dump(), user=g.current_user)
        return jsonify({"success": True, "data": created}), 201
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid intervention request.", "details": ve.errors()}), 422
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 404


@students_bp.route("/interventions/<int:intervention_id>", methods=["PATCH"])
@require_role("admin", "advisor")
def update_intervention(intervention_id: int):
    try:
        req = InterventionUpdateRequest(**(request.get_json(silent=True) or {}))
        updated = student_service.update_intervention(intervention_id, req.model_dump(), user=g.current_user)
        if not updated:
            return jsonify({"success": False, "error": "Intervention not found."}), 404
        return jsonify({"success": True, "data": updated}), 200
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid intervention update.", "details": ve.errors()}), 422
