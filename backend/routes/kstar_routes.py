"""
Machine Learning Models, Multi-Stage Inference, Batch Prediction, What-If, and Research Endpoints.
"""

from __future__ import annotations

import json
import os
import tempfile
from flask import Blueprint, jsonify, request
from pydantic import ValidationError

from backend.auth import get_current_user, require_role
from backend.schemas import PredictionRequest, WhatIfRequest
from backend.services.dataset_service import dataset_service
from backend.services.explainability_service import explainability_service
from backend.services.inference_service import inference_service
from backend.services.kstar_service import kstar_service
from backend.services.mapping_service import apply_institutional_mapping
from backend.services.registry_service import registry_service
from src.schema import CHECKPOINT_SEM2, CHECKPOINTS

kstar_bp = Blueprint("kstar", __name__)


@kstar_bp.route("/models/comparison", methods=["GET"])
def get_models_comparison():
    data = registry_service.get_comparison_data()
    return jsonify({"success": True, "data": data}), 200


@kstar_bp.route("/models/experiments", methods=["GET"])
def get_experiments_report():
    return jsonify({"success": True, "data": registry_service.get_experiments_report()}), 200


@kstar_bp.route("/models/registry", methods=["GET"])
def get_model_registry():
    return jsonify({
        "success": True,
        "data": {
            "manifest": registry_service.get_manifest(),
            "thresholds": registry_service.thresholds,
        },
    }), 200


@kstar_bp.route("/models/explain/global", methods=["GET"])
def get_global_explainability():
    cp = request.args.get("checkpoint", CHECKPOINT_SEM2)
    if cp not in CHECKPOINTS:
        return jsonify({"success": False, "error": f"Invalid checkpoint '{cp}'."}), 400
    return jsonify({
        "success": True,
        "checkpoint": cp,
        "data": explainability_service.get_global_importance(cp),
    }), 200


@kstar_bp.route("/models/predict", methods=["POST"])
def predict_model():
    raw = request.get_json(silent=True) or {}
    # Support both {"features": {...}, "model": "..."} and flat feature JSON
    if "features" not in raw and raw:
        payload = {"features": raw, "model": raw.get("model", "auto"), "checkpoint": raw.get("checkpoint", CHECKPOINT_SEM2)}
    else:
        payload = raw

    try:
        req = PredictionRequest(**payload)
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid prediction request.", "details": ve.errors()}), 422

    user = get_current_user()
    actor = user.get("username") if user else "guest_session"
    result = inference_service.predict_single(
        feature_dict=req.features,
        checkpoint=req.checkpoint,
        model_choice=req.model,
        student_id=req.student_id,
        save_to_history=req.save_to_history,
        actor=actor,
    )
    status_code = result.pop("status_code", 200 if result.get("success") else 400)
    return jsonify(result), status_code


@kstar_bp.route("/models/predict/batch", methods=["POST"])
def predict_batch():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded for batch prediction."}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"success": False, "error": "Empty filename."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in {".csv", ".xlsx", ".xls"}:
        return jsonify({"success": False, "error": "Unsupported file type. Use .csv or .xlsx."}), 400

    checkpoint = request.form.get("checkpoint", CHECKPOINT_SEM2)
    model_choice = request.form.get("model", "auto")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp_path = tmp.name

    try:
        file.save(tmp_path)
        df = dataset_service._read_tabular_file(tmp_path)
        raw_mapping = request.form.get("mapping_json")
        custom_map = json.loads(raw_mapping) if raw_mapping else None
        grade_scale = request.form.get("grade_scale", "20_point_native")
        df, mapping_audit = apply_institutional_mapping(df, custom_mapping=custom_map, grade_scale=grade_scale)

        user = get_current_user()
        actor = user.get("username") if user else "guest_session"
        res = inference_service.predict_batch(df, checkpoint=checkpoint, model_choice=model_choice, actor=actor)
        res["mapping_audit"] = mapping_audit
        return jsonify(res), 200
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 422
    except Exception as e:
        return jsonify({"success": False, "error": f"Batch prediction failed: {str(e)}"}), 500
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@kstar_bp.route("/models/compare-student", methods=["POST"])
def compare_models_student():
    raw = request.get_json(silent=True) or {}
    features = raw.get("features", raw)
    checkpoint = raw.get("checkpoint", CHECKPOINT_SEM2)
    if not features:
        return jsonify({"success": False, "error": "No student features provided."}), 400
    if checkpoint not in CHECKPOINTS:
        return jsonify({"success": False, "error": "Invalid checkpoint."}), 400
    return jsonify(inference_service.compare_models_for_student(features, checkpoint=checkpoint)), 200


@kstar_bp.route("/models/what-if", methods=["POST"])
def what_if_simulation():
    try:
        req = WhatIfRequest(**(request.get_json(silent=True) or {}))
    except ValidationError as ve:
        return jsonify({"success": False, "error": "Invalid What-If payload.", "details": ve.errors()}), 422

    res = inference_service.run_what_if(
        baseline_features=req.baseline_features,
        modified_features=req.modified_features,
        checkpoint=req.checkpoint,
        model_choice=req.model,
    )
    status_code = res.pop("status_code", 200 if res.get("success") else 422)
    return jsonify(res), status_code


@kstar_bp.route("/kstar/status", methods=["GET"])
def get_kstar_status():
    return jsonify({"success": True, "data": kstar_service.get_runtime_status()}), 200


@kstar_bp.route("/kstar/train", methods=["POST"])
@require_role("admin")
def train_kstar():
    result = kstar_service.train_model()
    if not result.get("success"):
        return jsonify(result), 503
    return jsonify(result), 200


@kstar_bp.route("/kstar/predict", methods=["POST"])
def predict_kstar():
    body = request.get_json(silent=True) or {}
    if not body:
        return jsonify({"success": False, "error": "No feature data provided for prediction."}), 400
    model_choice = body.get("model", "kstar")
    checkpoint = body.get("checkpoint", CHECKPOINT_SEM2)
    result = inference_service.predict_single(
        feature_dict=body,
        checkpoint=checkpoint,
        model_choice=model_choice,
    )
    status_code = result.pop("status_code", 200 if result.get("success") else 503)
    return jsonify(result), status_code


@kstar_bp.route("/model/metrics", methods=["GET"])
def get_model_metrics():
    return jsonify({"success": True, "data": kstar_service.get_metrics()}), 200


@kstar_bp.route("/predictions/recent", methods=["GET"])
def get_recent_predictions():
    return jsonify({"success": True, "data": inference_service.get_recent_predictions()}), 200
