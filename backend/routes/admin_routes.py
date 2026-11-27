"""Administration, Model Governance, Thresholds, and Operational Monitoring Routes."""

from __future__ import annotations

import json
from flask import Blueprint, g, jsonify, request
from pydantic import ValidationError

from backend.auth import create_user_account, require_role, update_user_status
from backend.database import get_db_session
from backend.db_models import AuditEvent, User
from backend.schemas import (
    ModelPromoteRequest,
    ModelRollbackRequest,
    ThresholdConfigRequest,
    UserCreateRequest,
    UserStatusRequest,
)
from backend.services.monitoring_service import monitoring_service
from backend.services.registry_service import registry_service

admin_bp = Blueprint("admin", __name__)


@admin_bp.route("/admin/monitoring", methods=["GET"])
@require_role("admin", "advisor")
def get_monitoring():
    return jsonify({
        "success": True,
        "data": {
            "operational": monitoring_service.get_operational_metrics(),
            "dataset_drift": monitoring_service.compute_dataset_drift(),
            "thresholds": registry_service.thresholds,
            "active_models": registry_service.get_manifest().get("active_models_by_checkpoint", {}),
        },
    }), 200


@admin_bp.route("/admin/models/promote", methods=["POST"])
@require_role("admin")
def promote_model():
    try:
        req = ModelPromoteRequest(**(request.get_json(silent=True) or {}))
        res = registry_service.promote_model(req.checkpoint, req.model_key)
        with get_db_session() as db:
            db.add(AuditEvent(
                actor_username=g.current_user.get("username", "admin"),
                action="promote_model",
                resource_type="model_registry",
                resource_id=f"{req.checkpoint}:{req.model_key}",
                details_json=json.dumps({**res, "reason": req.reason}),
            ))
        return jsonify({"success": True, "data": res}), 200
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid promotion payload.", "details": ve.errors()}), 422
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400


@admin_bp.route("/admin/models/rollback", methods=["POST"])
@require_role("admin")
def rollback_model():
    try:
        req = ModelRollbackRequest(**(request.get_json(silent=True) or {}))
        res = registry_service.rollback_model(req.checkpoint)
        with get_db_session() as db:
            db.add(AuditEvent(
                actor_username=g.current_user.get("username", "admin"),
                action="rollback_model",
                resource_type="model_registry",
                resource_id=f"{req.checkpoint}:{res['active_model']}",
                details_json=json.dumps({**res, "reason": req.reason}),
            ))
        return jsonify({"success": True, "data": res}), 200
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid rollback payload.", "details": ve.errors()}), 422
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400


@admin_bp.route("/admin/thresholds", methods=["POST"])
@require_role("admin")
def update_thresholds():
    try:
        req = ThresholdConfigRequest(**(request.get_json(silent=True) or {}))
        updated = registry_service.update_thresholds(req.moderate_risk, req.high_risk)
        with get_db_session() as db:
            db.add(AuditEvent(
                actor_username=g.current_user.get("username", "admin"),
                action="update_thresholds",
                resource_type="risk_config",
                resource_id="dropout_thresholds",
                details_json=json.dumps(updated),
            ))
        return jsonify({"success": True, "data": updated}), 200
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid threshold configuration.", "details": ve.errors()}), 422


@admin_bp.route("/admin/users", methods=["GET"])
@require_role("admin")
def list_users():
    with get_db_session() as db:
        users = db.query(User).order_by(User.id.asc()).all()
        return jsonify({
            "success": True,
            "data": [
                {
                    "id": u.id,
                    "username": u.username,
                    "full_name": u.full_name,
                    "email": u.email,
                    "role": u.role,
                    "is_active": u.is_active,
                    "created_at": u.created_at.isoformat() if u.created_at else None,
                }
                for u in users
            ],
        }), 200


@admin_bp.route("/admin/users", methods=["POST"])
@require_role("admin")
def create_user():
    try:
        req = UserCreateRequest(**(request.get_json(silent=True) or {}))
        created = create_user_account(req.username, req.full_name, req.email, req.password, req.role)
        with get_db_session() as db:
            db.add(AuditEvent(
                actor_username=g.current_user.get("username", "admin"),
                action="create_user",
                resource_type="user",
                resource_id=str(created["id"]),
                details_json=json.dumps({"username": created["username"], "role": created["role"]}),
            ))
        return jsonify({"success": True, "data": created}), 201
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid user payload.", "details": ve.errors()}), 422
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 409


@admin_bp.route("/admin/users/<int:user_id>", methods=["PATCH"])
@require_role("admin")
def patch_user(user_id: int):
    try:
        req = UserStatusRequest(**(request.get_json(silent=True) or {}))
        updated = update_user_status(user_id, req.is_active)
        if not updated:
            return jsonify({"success": False, "error": "User not found."}), 404
        with get_db_session() as db:
            db.add(AuditEvent(
                actor_username=g.current_user.get("username", "admin"),
                action="update_user_status",
                resource_type="user",
                resource_id=str(user_id),
                details_json=json.dumps({"is_active": req.is_active}),
            ))
        return jsonify({"success": True, "data": updated}), 200
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid user update.", "details": ve.errors()}), 422
