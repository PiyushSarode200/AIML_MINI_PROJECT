"""Export & Downloadable Reporting Endpoints."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from backend.auth import require_role
from backend.services.report_service import report_service
from src.schema import CHECKPOINT_SEM2, CHECKPOINTS

reports_bp = Blueprint("reports", __name__)


@reports_bp.route("/reports/clustering.csv", methods=["GET"])
def export_clustering_csv():
    csv_data = report_service.generate_clustering_csv()
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=cohort_clustering_report.csv"},
    )


@reports_bp.route("/reports/comparison.csv", methods=["GET"])
def export_comparison_csv():
    cp = request.args.get("checkpoint", CHECKPOINT_SEM2)
    if cp not in CHECKPOINTS:
        return jsonify({"success": False, "error": "Invalid checkpoint."}), 400
    csv_data = report_service.generate_model_comparison_csv(checkpoint=cp)
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=model_benchmark_{cp}.csv"},
    )


@reports_bp.route("/reports/student/<int:student_id>.html", methods=["GET"])
@require_role("admin", "advisor")
def export_student_html(student_id: int):
    html_doc = report_service.generate_student_support_html(student_id)
    if not html_doc:
        return jsonify({"success": False, "error": "Student not found."}), 404
    return Response(
        html_doc,
        mimetype="text/html",
        headers={"Content-Disposition": f"inline; filename=student_support_report_{student_id}.html"},
    )


@reports_bp.route("/reports/student/<int:student_id>.pdf", methods=["GET"])
@require_role("admin", "advisor")
def export_student_pdf(student_id: int):
    pdf_bytes = report_service.generate_student_support_pdf(student_id)
    if not pdf_bytes:
        return jsonify({"success": False, "error": "Student not found."}), 404
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=student_support_report_{student_id}.pdf"},
    )
