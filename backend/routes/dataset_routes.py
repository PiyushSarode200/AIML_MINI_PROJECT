"""Dataset exploration, data dictionary, audit, and safe upload endpoints."""

from __future__ import annotations

import json
import os
import uuid
from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

from backend.config import UPLOAD_FOLDER
from backend.services.dataset_service import dataset_service
from backend.services.mapping_service import apply_institutional_mapping, get_mapping_template
from backend.services.monitoring_service import monitoring_service

dataset_bp = Blueprint("dataset", __name__)

ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@dataset_bp.route("/dataset/summary", methods=["GET"])
def get_summary():
    try:
        summary = dataset_service.get_summary()
        return jsonify({"success": True, "data": summary}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@dataset_bp.route("/dataset/samples", methods=["GET"])
def get_samples():
    try:
        count = max(1, min(25, int(request.args.get("count", 6))))
        samples = dataset_service.get_sample_students(count)
        return jsonify({"success": True, "samples": samples}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@dataset_bp.route("/dataset/correlations", methods=["GET"])
def get_correlations():
    try:
        corrs = dataset_service.get_correlations()
        return jsonify({"success": True, "data": corrs}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@dataset_bp.route("/dataset/dictionary", methods=["GET"])
def get_data_dictionary():
    try:
        return jsonify({"success": True, "data": dataset_service.get_data_dictionary()}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@dataset_bp.route("/dataset/mapping-template", methods=["GET"])
def get_institutional_mapping_template():
    return jsonify({"success": True, "data": get_mapping_template()}), 200


@dataset_bp.route("/dataset/reset", methods=["POST"])
def reset_dataset():
    try:
        dataset_service.reset_to_benchmark()
        return jsonify({
            "success": True,
            "message": "Active exploration dataset reset to immutable UCI benchmark.",
            "summary": dataset_service.get_summary(),
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@dataset_bp.route("/dataset/upload", methods=["POST"])
def upload_dataset():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part in the request."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"success": False, "error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": "Unsupported file type. Upload a CSV (.csv) or Excel (.xlsx, .xls) file.",
        }), 400

    safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
    save_path = os.path.join(UPLOAD_FOLDER, safe_name)

    try:
        file.save(save_path)
        temp_df = dataset_service._read_tabular_file(save_path)

        raw_mapping = request.form.get("mapping_json")
        custom_map = json.loads(raw_mapping) if raw_mapping else None
        grade_scale = request.form.get("grade_scale", "20_point_native")
        temp_df, mapping_audit = apply_institutional_mapping(temp_df, custom_mapping=custom_map, grade_scale=grade_scale)

        validation = dataset_service.validate_dataset(temp_df, require_target=False)

        if not validation["is_valid"]:
            if os.path.exists(save_path):
                os.remove(save_path)
            return jsonify({
                "success": False,
                "error": "Uploaded dataset failed 36-feature canonical schema validation.",
                "validation": validation,
                "mapping_audit": mapping_audit,
                "message": f"Missing {len(validation['missing_features'])} required canonical feature(s).",
            }), 422

        # Save mapped normalized file if column renaming occurred so DatasetService reflects canonical headers
        if mapping_audit["renamed_columns"] or mapping_audit["scale_factor"] != 1.0:
            mapped_path = os.path.join(UPLOAD_FOLDER, f"mapped_{safe_name}.csv")
            temp_df.to_csv(mapped_path, sep=";", index=False)
            if os.path.exists(save_path):
                os.remove(save_path)
            save_path = mapped_path

        dataset_service.load_dataset(save_path, is_custom=True, label=f"Uploaded Cohort ({secure_filename(file.filename)})")
        summary = dataset_service.get_summary()
        drift = monitoring_service.compute_dataset_drift()
        return jsonify({
            "success": True,
            "message": f"Cohort '{secure_filename(file.filename)}' validated for exploration (benchmark models remain untouched).",
            "validation": validation,
            "mapping_audit": mapping_audit,
            "summary": summary,
            "drift": drift,
        }), 200

    except Exception as e:
        if os.path.exists(save_path):
            os.remove(save_path)
        dataset_service.reset_to_benchmark()
        return jsonify({"success": False, "error": f"Failed to process dataset: {str(e)}"}), 400
