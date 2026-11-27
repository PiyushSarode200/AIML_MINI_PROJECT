"""
Authentication & Role-Based Access Control (RBAC) Module.
Uses Werkzeug PBKDF2 password hashing and HMAC-SHA256 stateless signed tokens.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import hmac
import json
import os
import threading
import time
from collections import defaultdict
from typing import Callable, Optional

from flask import g, jsonify, request
from werkzeug.security import check_password_hash, generate_password_hash

from backend.config import DEMO_AUTH_ENABLED, SECRET_KEY, TOKEN_TTL_SECONDS
from backend.database import get_db_session
from backend.db_models import User

_LOGIN_ATTEMPTS: dict[str, list[float]] = defaultdict(list)
_RATE_LOCK = threading.Lock()
MAX_LOGIN_ATTEMPTS = 8
RATE_WINDOW_SECONDS = 60


def check_login_rate_limit(key: str) -> bool:
    """Return True if request is allowed, False if rate-limited."""
    now = time.time()
    with _RATE_LOCK:
        attempts = [t for t in _LOGIN_ATTEMPTS[key] if now - t < RATE_WINDOW_SECONDS]
        _LOGIN_ATTEMPTS[key] = attempts
        return len(attempts) < MAX_LOGIN_ATTEMPTS


def record_failed_login(key: str) -> None:
    now = time.time()
    with _RATE_LOCK:
        _LOGIN_ATTEMPTS[key].append(now)


def clear_login_attempts(key: str) -> None:
    with _RATE_LOCK:
        _LOGIN_ATTEMPTS.pop(key, None)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_access_token(user_id: int, username: str, role: str) -> str:
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    payload_dict = {
        "sub": user_id,
        "username": username,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    payload = _b64url_encode(json.dumps(payload_dict).encode("utf-8"))
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def verify_access_token(token: str) -> Optional[dict]:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if payload.get("exp", 0) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def get_current_user() -> Optional[dict]:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    token = auth_header[7:].strip()
    return verify_access_token(token)


def require_auth(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        user = get_current_user()
        if not user:
            return jsonify({"success": False, "error": "Authentication required. Provide Bearer token."}), 401
        g.current_user = user
        return fn(*args, **kwargs)
    return wrapper


def require_role(*allowed_roles: str) -> Callable:
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            user = get_current_user()
            if not user:
                return jsonify({"success": False, "error": "Authentication required."}), 401
            if user.get("role") not in allowed_roles:
                return jsonify({
                    "success": False,
                    "error": f"Insufficient permissions. Required role: {', '.join(allowed_roles)}.",
                }), 403
            g.current_user = user
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def seed_default_users() -> None:
    """Create default demonstration advisor & admin users if database has no users."""
    if not DEMO_AUTH_ENABLED:
        return
    admin_pw = os.environ.get("DEMO_ADMIN_PASSWORD", "Admin@Demo2026")
    advisor_pw = os.environ.get("DEMO_ADVISOR_PASSWORD", "Advisor@Demo2026")

    with get_db_session() as db:
        if db.query(User).count() == 0:
            db.add_all([
                User(
                    username="admin",
                    full_name="Academic Systems Administrator (Demo)",
                    email="admin@demo.edu",
                    password_hash=generate_password_hash(admin_pw),
                    role="admin",
                    is_active=True,
                ),
                User(
                    username="advisor",
                    full_name="Faculty Academic Advisor (Demo)",
                    email="advisor@demo.edu",
                    password_hash=generate_password_hash(advisor_pw),
                    role="advisor",
                    is_active=True,
                ),
            ])


def authenticate_user(username: str, password: str) -> Optional[dict]:
    with get_db_session() as db:
        user = db.query(User).filter(User.username == username, User.is_active == True).first()  # noqa: E712
        if not user or not check_password_hash(user.password_hash, password):
            return None
        token = create_access_token(user.id, user.username, user.role)
        return {
            "token": token,
            "user": {
                "id": user.id,
                "username": user.username,
                "full_name": user.full_name,
                "email": user.email,
                "role": user.role,
            },
        }


def create_user_account(username: str, full_name: str, email: str, password: str, role: str = "advisor") -> dict:
    if role not in ("admin", "advisor"):
        raise ValueError("Role must be 'admin' or 'advisor'.")
    with get_db_session() as db:
        if db.query(User).filter((User.username == username) | (User.email == email)).first():
            raise ValueError("Username or email already registered.")
        u = User(
            username=username,
            full_name=full_name,
            email=email,
            password_hash=generate_password_hash(password),
            role=role,
            is_active=True,
        )
        db.add(u)
        db.flush()
        return {"id": u.id, "username": u.username, "full_name": u.full_name, "email": u.email, "role": u.role, "is_active": u.is_active}


def update_user_status(user_id: int, is_active: bool) -> Optional[dict]:
    with get_db_session() as db:
        u = db.get(User, user_id)
        if not u:
            return None
        u.is_active = bool(is_active)
        return {"id": u.id, "username": u.username, "role": u.role, "is_active": u.is_active}
