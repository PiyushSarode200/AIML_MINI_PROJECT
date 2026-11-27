"""Health check and environment status endpoint."""

from __future__ import annotations

from flask import Blueprint, jsonify
from sqlalchemy import text

from backend.database import get_db_session
from backend.services.clustering_service import clustering_service
from backend.services.dataset_service import dataset_service
from backend.services.kstar_service import kstar_service
from backend.services.registry_service import registry_service

health_bp = Blueprint("health", __name__)


@health_bp.route("/health", methods=["GET"])
def health_check():
    df_loaded = dataset_service._df is not None
    kstar_status = kstar_service.get_runtime_status()
    has_clusters = clustering_service.current_results is not None
    manifest = registry_service.get_manifest()

    db_ok = False
    try:
        with get_db_session() as db:
            db.execute(text("SELECT 1"))
            db_ok = True
    except Exception:
        db_ok = False

    return jsonify({
        "status": "healthy" if (df_loaded and db_ok) else "degraded",
        "system": "Student Success Intelligence & Early Warning System",
        "version": "2.0.0",
        "database_connected": db_ok,
        "dataset_loaded": df_loaded,
        "dataset_label": dataset_service.active_dataset_label,
        "is_custom_upload": dataset_service.is_custom_upload,
        "dataset_records": len(dataset_service._df) if df_loaded and dataset_service._df is not None else 0,
        "clustering_ready": True,
        "clustering_active": has_clusters,
        "kstar_status": kstar_status["status"],
        "weka_ready": kstar_status["is_ready"],
        "weka_bridge_ready": kstar_status["bridge_worker_available"],
        "active_checkpoint_models": manifest.get("active_models_by_checkpoint", {}),
        "thresholds": registry_service.thresholds,
    }), 200
