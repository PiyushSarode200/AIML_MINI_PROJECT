"""Verification suite for Phase C-E features: abstention, mapping, outcomes, governance, security, and DB CLI."""

import glob
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys

import pytest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.app import create_app  # noqa: E402
from backend.auth import create_access_token  # noqa: E402
from backend.config import DEFAULT_DB_PATH  # noqa: E402
from backend.database import get_db_session  # noqa: E402
from backend.db_models import AcademicRecord, PredictionLog, Student, User  # noqa: E402


@pytest.fixture
def app_instance():
    app = create_app()
    app.config["TESTING"] = True
    return app


@pytest.fixture
def client(app_instance):
    with app_instance.test_client() as test_client:
        yield test_client


@pytest.fixture
def admin_headers(app_instance):
    with app_instance.app_context():
        with get_db_session() as session:
            admin_user = session.query(User).filter_by(role="admin", is_active=True).first()
            token = create_access_token(admin_user.id, admin_user.username, admin_user.role)
            return {"Authorization": f"Bearer {token}"}


def test_abstention_missing_checkpoint_core_features(client):
    """Semester predictions without target semester academic inputs must abstain instead of silent median-fill."""
    res_sem2 = client.post(
        "/api/models/predict",
        json={
            "checkpoint": "semester_2",
            "model": "hist_gradient_boosting",
            "features": {
                "Admission grade": 135.0,
                "Age at enrollment": 20,
                "Tuition fees up to date": 1,
                "Curricular units 1st sem (enrolled)": 6,
                "Curricular units 1st sem (approved)": 6,
                "Curricular units 1st sem (grade)": 14.0,
            },
            "save_to_history": False,
        },
    )
    assert res_sem2.status_code == 200
    body_sem2 = res_sem2.get_json()
    assert body_sem2["abstained"] is True
    assert body_sem2["predicted_class"] == "Abstained"
    assert body_sem2["abstention_reason"]

    # Admission checkpoint succeeds cleanly with those admission fields.
    res_adm = client.post(
        "/api/models/predict",
        json={
            "checkpoint": "admission",
            "model": "auto",
            "features": {
                "Admission grade": 135.0,
                "Age at enrollment": 20,
                "Tuition fees up to date": 1,
                "Scholarship holder": 1,
                "Debtor": 0,
            },
            "save_to_history": False,
        },
    )
    assert res_adm.status_code == 200
    body_adm = res_adm.get_json()
    assert body_adm["abstained"] is False
    assert body_adm["predicted_class"] in ("Dropout", "Enrolled", "Graduate")


def test_mapping_template_and_batch_cgpa_scaling(client):
    """Institutional mapping template and custom header + 10-point CGPA conversion work end-to-end."""
    tmpl_res = client.get("/api/dataset/mapping-template")
    assert tmpl_res.status_code == 200
    tmpl = tmpl_res.get_json()["data"]
    assert "canonical_features" in tmpl
    assert "10_point_cgpa" in tmpl["supported_grade_scales"]

    csv_content = (
        "stu_code,adm_score,age_years,fee_paid,sem2_enrolled,sem2_approved,sem2_gpa\n"
        "INST-001,138.5,20,1,6,6,8.25\n"
        "INST-002,110.0,25,0,6,1,4.50\n"
    )
    mapping_payload = json.dumps(
        {
            "adm_score": "Admission grade",
            "age_years": "Age at enrollment",
            "fee_paid": "Tuition fees up to date",
            "sem2_enrolled": "Curricular units 2nd sem (enrolled)",
            "sem2_approved": "Curricular units 2nd sem (approved)",
            "sem2_gpa": "Curricular units 2nd sem (grade)",
        }
    )
    data = {
        "file": (io.BytesIO(csv_content.encode("utf-8")), "cohort.csv"),
        "checkpoint": "semester_2",
        "model": "auto",
        "grade_scale": "10_point_cgpa",
        "mapping_json": mapping_payload,
    }
    batch_res = client.post("/api/models/predict/batch", data=data, content_type="multipart/form-data")
    assert batch_res.status_code == 200
    body = batch_res.get_json()
    assert body["valid_rows"] == 2
    assert body["predictions"][0]["abstained"] is False
    assert body["mapping_audit"]["grade_scale_applied"] == "10_point_cgpa"
    assert body["mapping_audit"]["scale_factor"] == 2.0
    assert body["mapping_audit"]["renamed_columns"]["adm_score"] == "Admission grade"


def test_observed_outcome_tracking_and_xss_safe_report(client, admin_headers, app_instance):
    """Recording observed outcome updates monitoring metrics and HTML report escapes XSS payloads."""
    create_res = client.post(
        "/api/students",
        headers=admin_headers,
        json={
            "student_code": "DEMO-TEST-XSS-1",
            "display_label": "Synthetic XSS Check Student",
            "department": "<script>alert('xss')</script>Computer Science",
            "admission_grade": 136.0,
            "age_at_enrollment": 19,
            "tuition_up_to_date": True,
            "checkpoint": "admission",
            "features": {
                "Admission grade": 136.0,
                "Age at enrollment": 19,
                "Tuition fees up to date": 1,
                "Scholarship holder": 1,
                "Debtor": 0,
            },
            "is_demo": True,
        },
    )
    assert create_res.status_code in (200, 201)
    student_id = create_res.get_json()["data"]["id"]

    try:
        assess_res = client.post(
            f"/api/students/{student_id}/predict",
            headers=admin_headers,
            json={"checkpoint": "admission", "model": "auto"},
        )
        assert assess_res.status_code == 200

        outcome_res = client.post(
            f"/api/students/{student_id}/outcome",
            headers=admin_headers,
            json={"observed_outcome": "Graduate"},
        )
        assert outcome_res.status_code == 200
        assert outcome_res.get_json()["data"]["observed_outcome"] == "Graduate"

        mon_res = client.get("/api/admin/monitoring", headers=admin_headers)
        assert mon_res.status_code == 200
        tracking = mon_res.get_json()["data"]["operational"]["observed_outcome_tracking"]
        assert tracking["evaluated_students_count"] >= 1

        rep_res = client.get(f"/api/reports/student/{student_id}.html", headers=admin_headers)
        assert rep_res.status_code == 200
        html_body = rep_res.data.decode("utf-8")
        assert "<script>alert('xss')</script>" not in html_body
        assert "&lt;script&gt;alert" in html_body
    finally:
        with app_instance.app_context():
            with get_db_session() as session:
                session.query(PredictionLog).filter_by(student_id=student_id).delete()
                session.query(AcademicRecord).filter_by(student_id=student_id).delete()
                session.query(Student).filter_by(id=student_id).delete()


def test_sqli_search_and_upload_path_traversal(client, admin_headers):
    """SQL injection search payloads and path traversal upload filenames must be harmlessly sanitized."""
    sqli_res = client.get("/api/students?search=' OR 1=1 --", headers=admin_headers)
    assert sqli_res.status_code == 200
    assert sqli_res.get_json()["data"] == []

    trav_data = {
        "file": (io.BytesIO(b"Admission grade,Age at enrollment\n130,20\n"), "../../outside_traversal.csv"),
        "checkpoint": "admission",
    }
    trav_res = client.post("/api/models/predict/batch", data=trav_data, content_type="multipart/form-data")
    assert trav_res.status_code == 200
    assert not os.path.exists(os.path.join(ROOT_DIR, "outside_traversal.csv"))


def test_model_promotion_rollback_and_user_lifecycle(client, admin_headers, app_instance):
    """Admin can promote + rollback active model without losing registry state, and create/disable users."""
    reg_before = client.get("/api/models/registry").get_json()["data"]["manifest"]["active_models_by_checkpoint"]["semester_2"]

    prom_res = client.post(
        "/api/admin/models/promote",
        headers=admin_headers,
        json={"checkpoint": "semester_2", "model_key": "random_forest", "reason": "Automated rollback test"},
    )
    assert prom_res.status_code == 200
    assert prom_res.get_json()["data"]["active_model"] == "random_forest"

    rb_res = client.post(
        "/api/admin/models/rollback",
        headers=admin_headers,
        json={"checkpoint": "semester_2", "reason": "Restore pre-test active model"},
    )
    assert rb_res.status_code == 200
    assert rb_res.get_json()["data"]["active_model"] == reg_before

    usr_res = client.post(
        "/api/admin/users",
        headers=admin_headers,
        json={
            "username": "temp_advisor_check",
            "full_name": "Temporary Advisor Check",
            "password": "TempAdvisor#2026",
            "role": "advisor",
            "email": "temp@example.edu",
        },
    )
    assert usr_res.status_code in (200, 201)
    user_id = usr_res.get_json()["data"]["id"]

    try:
        patch_res = client.patch(
            f"/api/admin/users/{user_id}",
            headers=admin_headers,
            json={"is_active": False},
        )
        assert patch_res.status_code == 200
        assert patch_res.get_json()["data"]["is_active"] is False

        login_res = client.post(
            "/api/auth/login",
            json={"username": "temp_advisor_check", "password": "TempAdvisor#2026"},
            environ_base={"REMOTE_ADDR": "10.88.88.1"},
        )
        assert login_res.status_code in (401, 403)
    finally:
        with app_instance.app_context():
            with get_db_session() as session:
                session.query(User).filter_by(id=user_id).delete()


def test_login_rate_limiting_returns_429(client):
    """Repeated failed login attempts from the same IP are blocked with HTTP 429."""
    ip_env = {"REMOTE_ADDR": "10.77.77.77"}
    statuses = []
    for _ in range(9):
        res = client.post(
            "/api/auth/login",
            json={"username": "nonexistent_probe", "password": "wrong_password"},
            environ_base=ip_env,
        )
        statuses.append(res.status_code)
    assert statuses[0] == 401
    assert statuses[-1] == 429


def test_kmeans_custom_feature_subset(client):
    """K-Means endpoint supports explicit feature subsets >= 2 columns and returns cleanly."""
    res = client.post(
        "/api/clustering/train",
        json={
            "n_clusters": 4,
            "features": [
                "Admission grade",
                "Curricular units 1st sem (approved)",
                "Curricular units 2nd sem (grade)",
            ],
        },
    )
    assert res.status_code == 200
    body = res.get_json()["data"]
    assert body["n_clusters"] == 4
    assert body["features_used"] == [
        "Admission grade",
        "Curricular units 1st sem (approved)",
        "Curricular units 2nd sem (grade)",
    ]
    reset_res = client.post("/api/clustering/train", json={"n_clusters": 3})
    assert reset_res.status_code == 200


def test_manage_db_verify_backup_restore(tmp_path):
    """manage_db.py verify, backup, and restore commands execute cleanly on an isolated SQLite DB."""
    backup_dir = tmp_path / "backups"
    restored_db = tmp_path / "db_restored.sqlite3"
    if os.path.exists(DEFAULT_DB_PATH):
        shutil.copy2(DEFAULT_DB_PATH, restored_db)

    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{str(restored_db).replace(os.sep, '/')}"
    manage_script = os.path.join(ROOT_DIR, "backend", "manage_db.py")

    verify_proc = subprocess.run(
        [sys.executable, manage_script, "verify"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr
    assert "schema_valid': True" in verify_proc.stdout
    assert "'users'" in verify_proc.stdout

    backup_proc = subprocess.run(
        [sys.executable, manage_script, "backup", "--file", str(backup_dir)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert backup_proc.returncode == 0, backup_proc.stderr
    backups = glob.glob(str(backup_dir / "student_analytics_*.db"))
    assert len(backups) == 1

    restore_proc = subprocess.run(
        [sys.executable, manage_script, "restore", "--file", backups[0]],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert restore_proc.returncode == 0, restore_proc.stderr
    with sqlite3.connect(str(restored_db)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"users", "students", "prediction_logs", "interventions"}.issubset(tables)


def test_student_native_pdf_report(client, admin_headers, app_instance):
    """Native PDF endpoint returns a valid parseable %PDF- document containing student details and interventions."""
    import re
    import zlib

    from backend.db_models import Intervention

    # Unauthenticated request rejected
    unauth_res = client.get("/api/reports/student/1.pdf")
    assert unauth_res.status_code == 401

    # Nonexistent student returns 404
    missing_res = client.get("/api/reports/student/999999.pdf", headers=admin_headers)
    assert missing_res.status_code == 404

    create_res = client.post(
        "/api/students",
        headers=admin_headers,
        json={
            "student_code": "DEMO-PDF-901",
            "display_label": "PDF Verification Student",
            "department": "Mechanical Engineering",
            "admission_grade": 141.0,
            "age_at_enrollment": 19,
            "tuition_up_to_date": True,
            "checkpoint": "admission",
            "features": {
                "Admission grade": 141.0,
                "Age at enrollment": 19,
                "Tuition fees up to date": 1,
                "Scholarship holder": 1,
                "Debtor": 0,
            },
            "is_demo": True,
        },
    )
    assert create_res.status_code in (200, 201)
    student_id = create_res.get_json()["data"]["id"]

    try:
        iv_res = client.post(
            "/api/interventions",
            headers=admin_headers,
            json={
                "student_id": student_id,
                "category": "academic",
                "action_plan": "Assign weekly mathematics problem-solving lab mentor.",
            },
        )
        assert iv_res.status_code in (200, 201)

        pdf_res = client.get(f"/api/reports/student/{student_id}.pdf", headers=admin_headers)
        assert pdf_res.status_code == 200
        assert pdf_res.mimetype == "application/pdf"
        assert pdf_res.data.startswith(b"%PDF-")
        assert b"%%EOF" in pdf_res.data

        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(pdf_res.data))
            assert len(reader.pages) >= 1
            extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            streams = re.findall(rb"stream\n(.*?)\nendstream", pdf_res.data, flags=re.S)
            extracted = "\n".join(zlib.decompress(s).decode("latin-1") for s in streams)

        assert "DEMO-PDF-901" in extracted
        assert "Mechanical Engineering" in extracted
        assert "weekly mathematics" in extracted
    finally:
        with app_instance.app_context():
            with get_db_session() as session:
                session.query(Intervention).filter_by(student_id=student_id).delete()
                session.query(PredictionLog).filter_by(student_id=student_id).delete()
                session.query(AcademicRecord).filter_by(student_id=student_id).delete()
                session.query(Student).filter_by(id=student_id).delete()


def test_kstar_isolated_arff_cli_fallback():
    """K-Star service falls back cleanly to isolated temporary ARFF Weka CLI execution when bridge is disabled."""
    from backend.services.kstar_service import kstar_service

    query = {
        "Admission grade": 135.0,
        "Previous qualification (grade)": 130.0,
        "Age at enrollment": 20,
        "Tuition fees up to date": 1,
        "Debtor": 0,
        "Scholarship holder": 1,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (approved)": 5,
        "Curricular units 1st sem (grade)": 13.5,
        "Curricular units 2nd sem (enrolled)": 6,
        "Curricular units 2nd sem (approved)": 5,
        "Curricular units 2nd sem (grade)": 14.0,
    }
    orig_bridge_flag = kstar_service.has_bridge_class
    try:
        kstar_service.has_bridge_class = False
        res = kstar_service.predict(query, checkpoint="semester_2")
        assert res["success"] is True, res
        assert res["predicted_class"] in ("Dropout", "Enrolled", "Graduate")
        assert sum(res["probabilities"].values()) == pytest.approx(100.0, abs=0.5)
    finally:
        kstar_service.has_bridge_class = orig_bridge_flag


def test_dataset_drift_monitoring_flags_shift(client, admin_headers):
    """Uploading a distribution-shifted dataset triggers compute_dataset_drift detection, then resets cleanly."""
    import pandas as pd

    from backend.config import DEFAULT_DATASET_PATH, UPLOAD_FOLDER

    before_uploads = set(os.listdir(UPLOAD_FOLDER)) if os.path.exists(UPLOAD_FOLDER) else set()
    df_bench = pd.read_csv(DEFAULT_DATASET_PATH, sep=";").head(5).copy()
    df_bench["Admission grade"] = 195.0
    df_bench["Curricular units 2nd sem (approved)"] = 0
    df_bench["Curricular units 2nd sem (grade)"] = 0.0
    csv_bytes = df_bench.to_csv(index=False).encode("utf-8")

    try:
        up_res = client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(csv_bytes), "shifted_cohort.csv")},
            content_type="multipart/form-data",
        )
        assert up_res.status_code == 200, up_res.get_json()
        drift_payload = up_res.get_json()["drift"]
        assert drift_payload["drift_detected"] is True
        assert drift_payload["status"] == "custom_cohort_compared"

        mon_res = client.get("/api/admin/monitoring", headers=admin_headers)
        assert mon_res.status_code == 200
        assert mon_res.get_json()["data"]["dataset_drift"]["drift_detected"] is True
    finally:
        reset_res = client.post("/api/dataset/reset")
        assert reset_res.status_code == 200
        if os.path.exists(UPLOAD_FOLDER):
            for fname in set(os.listdir(UPLOAD_FOLDER)) - before_uploads:
                try:
                    os.remove(os.path.join(UPLOAD_FOLDER, fname))
                except OSError:
                    pass


def test_controlled_retrain_preserves_approved_manifest():
    """Controlled retraining without --auto-promote must preserve existing active checkpoint models & history."""
    from src.train_supervised import build_controlled_manifest_payload

    existing = {
        "active_models_by_checkpoint": {
            "admission": "random_forest",
            "semester_1": "logistic_regression",
            "semester_2": "random_forest",
        },
        "promotion_history": {"semester_2": ["soft_voting_ensemble"]},
    }
    dummy_reg = {
        "admission:hist_gradient_boosting": {},
        "admission:random_forest": {},
        "semester_1:logistic_regression": {},
        "semester_1:stacking_ensemble": {},
        "semester_2:soft_voting_ensemble": {},
        "semester_2:random_forest": {},
    }
    dummy_diag = {
        "admission": {"recommended_model_key": "hist_gradient_boosting"},
        "semester_1": {"recommended_model_key": "stacking_ensemble"},
        "semester_2": {"recommended_model_key": "soft_voting_ensemble"},
    }
    preserved = build_controlled_manifest_payload(existing, dummy_reg, dummy_diag, auto_promote=False)
    assert preserved["active_models_by_checkpoint"]["semester_2"] == "random_forest"
    assert preserved["promotion_history"] == {"semester_2": ["soft_voting_ensemble"]}

    promoted = build_controlled_manifest_payload(existing, dummy_reg, dummy_diag, auto_promote=True)
    assert promoted["active_models_by_checkpoint"]["semester_2"] == "soft_voting_ensemble"
