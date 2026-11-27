"""Authentication routes."""

from __future__ import annotations

from flask import Blueprint, g, jsonify, request
from pydantic import ValidationError

from backend.auth import (
    authenticate_user,
    check_login_rate_limit,
    clear_login_attempts,
    record_failed_login,
    require_auth,
)
from backend.config import DEMO_AUTH_ENABLED
from backend.database import get_db_session
from backend.db_models import AuditEvent
from backend.schemas import LoginRequest

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/auth/login", methods=["POST"])
def login():
    try:
        req = LoginRequest(**(request.get_json(silent=True) or {}))
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid login payload", "details": ve.errors()}), 400

    rate_key = f"{request.remote_addr or 'local'}:{req.username}"
    if not check_login_rate_limit(rate_key):
        return jsonify({
            "success": False,
            "error": "Too many failed login attempts. Please wait 60 seconds before retrying.",
        }), 429

    auth_res = authenticate_user(req.username, req.password)
    if not auth_res:
        record_failed_login(rate_key)
        return jsonify({"success": False, "error": "Invalid username or password."}), 401

    clear_login_attempts(rate_key)
    with get_db_session() as db:
        db.add(AuditEvent(actor_username=req.username, action="login", resource_type="session", resource_id=req.username))

    return jsonify({"success": True, **auth_res}), 200


@auth_bp.route("/auth/me", methods=["GET"])
@require_auth
def me():
    return jsonify({"success": True, "user": g.current_user}), 200


@auth_bp.route("/auth/demo-status", methods=["GET"])
def demo_status():
    return jsonify({
        "success": True,
        "demo_auth_enabled": DEMO_AUTH_ENABLED,
        "demo_accounts": [
            {"username": "advisor", "role": "advisor", "label": "Faculty Academic Advisor"},
            {"username": "admin", "role": "admin", "label": "System Administrator"},
        ] if DEMO_AUTH_ENABLED else [],
    }), 200
