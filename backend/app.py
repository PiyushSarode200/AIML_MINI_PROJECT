"""
Flask Application Entry Point for Student Success Intelligence & Early Warning System.
"""

from __future__ import annotations

import logging
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from flask import Flask, jsonify
from flask_cors import CORS

from backend.auth import seed_default_users
from backend.config import CORS_ORIGINS, DEBUG, MAX_UPLOAD_BYTES, PORT
from backend.database import Base, engine
from backend.routes import (
    admin_bp,
    auth_bp,
    clustering_bp,
    dataset_bp,
    health_bp,
    kstar_bp,
    reports_bp,
    students_bp,
)
from backend.services.student_service import evaluate_unassessed_demo_students, seed_demo_students

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def init_persistence():
    Base.metadata.create_all(bind=engine)
    seed_default_users()
    seed_demo_students()
    try:
        evaluate_unassessed_demo_students()
    except Exception as exc:
        logger.warning("Initial demo student evaluation deferred: %s", exc)


def create_app(initialize_db: bool = True) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    CORS(
        app,
        resources={
            r"/api/*": {
                "origins": CORS_ORIGINS,
                "methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                "allow_headers": ["Content-Type", "Authorization"],
            }
        },
    )

    if initialize_db:
        init_persistence()

    # Register blueprints under /api (preserving backward compatibility) and /api/v1
    for bp in [health_bp, auth_bp, dataset_bp, clustering_bp, kstar_bp, students_bp, admin_bp, reports_bp]:
        app.register_blueprint(bp, url_prefix="/api")
        app.register_blueprint(bp, url_prefix="/api/v1", name=f"v1_{bp.name}")

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"success": False, "error": "Endpoint not found."}), 404

    @app.errorhandler(413)
    def payload_too_large(e):
        return jsonify({"success": False, "error": f"File exceeds maximum allowed upload size ({MAX_UPLOAD_BYTES // (1024*1024)} MB)."}), 413

    @app.errorhandler(500)
    def server_error(e):
        logger.exception("Unhandled internal error: %s", e)
        return jsonify({"success": False, "error": "Internal server error occurred."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    logger.info("Starting Student Success Intelligence Backend on port %s (debug=%s)...", PORT, DEBUG)
    app.run(host="127.0.0.1" if not DEBUG else "0.0.0.0", port=PORT, debug=DEBUG)
