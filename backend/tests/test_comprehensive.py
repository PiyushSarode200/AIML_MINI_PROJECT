"""
Comprehensive Pytest QA, Security, Concurrency, ML Validity, and Workflow Test Suite.
"""

from __future__ import annotations

import concurrent.futures
import io
import os
import tempfile

import pytest

# Isolate test DB before importing backend app
_TMP_DIR = tempfile.mkdtemp(prefix="aiml_pytest_")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_TMP_DIR, 'pytest.db').replace(chr(92), '/')}"

from backend.app import create_app  # noqa: E402
from backend.services.dataset_service import dataset_service  # noqa: E402
from backend.services.kstar_service import kstar_service  # noqa: E402
from backend.services.registry_service import registry_service  # noqa: E402


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def _login(client, username: str, password: str) -> str:
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200
    return res.get_json()["token"]


def test_all_checkpoints_and_models_predict_cleanly(client):
    sample = {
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
    for cp in ["admission", "semester_1", "semester_2"]:
        for model_key in ["auto", "logistic_regression", "random_forest", "decision_tree", "hist_gradient_boosting"]:
            res = client.post(
                "/api/models/predict",
                json={"checkpoint": cp, "model": model_key, "features": sample, "save_to_history": False},
            )
            assert res.status_code == 200, f"{cp}/{model_key} failed: {res.get_json()}"
            body = res.get_json()
            assert body["success"] is True
            assert body["checkpoint"] == cp
            assert 0.0 <= body["dropout_probability"] <= 100.0
            assert sum(body["probabilities"].values()) == pytest.approx(100.0, abs=0.5)
            assert body["explanation"] is not None


def test_input_validation_rejects_invalid_and_domain_violations(client):
    # Empty body
    res_empty = client.post("/api/models/predict", json={})
    assert res_empty.status_code == 422

    # Out of range admission grade
    res_range = client.post(
        "/api/models/predict",
        json={
            "checkpoint": "admission",
            "features": {"Admission grade": 999.0, "Age at enrollment": 20, "Tuition fees up to date": 1},
        },
    )
    assert res_range.status_code == 422

    # Domain violation: approved > enrolled
    res_domain = client.post(
        "/api/models/predict",
        json={
            "checkpoint": "semester_2",
            "features": {
                "Admission grade": 130.0,
                "Age at enrollment": 20,
                "Curricular units 2nd sem (enrolled)": 4,
                "Curricular units 2nd sem (approved)": 8,
            },
        },
    )
    assert res_domain.status_code == 422
    assert any("cannot exceed enrolled" in e for e in res_domain.get_json()["validation_errors"])


def test_missing_features_trigger_explicit_uncertainty_warning(client):
    res = client.post(
        "/api/models/predict",
        json={
            "checkpoint": "semester_2",
            "model": "hist_gradient_boosting",
            "features": {"Admission grade": 130.0, "Age at enrollment": 21, "Tuition fees up to date": 1},
            "save_to_history": False,
        },
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["missing_features_count"] == 33
    assert "High Uncertainty" in body["uncertainty_level"]
    assert body["abstained"] is True
    assert body["predicted_class"] == "Abstained"
    assert len(body["warnings"]) >= 1


def test_clustering_does_not_break_logistic_regression(client):
    res_cl = client.post("/api/clustering/train", json={"n_clusters": 4})
    assert res_cl.status_code == 200

    res_lr = client.post(
        "/api/models/predict",
        json={
            "checkpoint": "semester_2",
            "model": "logistic_regression",
            "features": {
                "Admission grade": 120.0,
                "Age at enrollment": 22,
                "Tuition fees up to date": 0,
                "Debtor": 1,
                "Curricular units 2nd sem (enrolled)": 6,
                "Curricular units 2nd sem (approved)": 2,
                "Curricular units 2nd sem (grade)": 9.5,
            },
            "save_to_history": False,
        },
    )
    assert res_lr.status_code == 200
    body = res_lr.get_json()
    assert body["abstained"] is False
    assert body["predicted_class"] in ("Dropout", "Enrolled", "Graduate")


def test_kstar_concurrent_thread_safety():
    sample = {
        "Admission grade": 132.0,
        "Age at enrollment": 20,
        "Curricular units 1st sem (approved)": 5,
        "Curricular units 1st sem (grade)": 13.0,
        "Curricular units 2nd sem (approved)": 5,
        "Curricular units 2nd sem (grade)": 13.2,
        "Tuition fees up to date": 1,
    }

    def _call(_idx):
        return kstar_service.predict(sample, checkpoint="semester_2")

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(_call, range(5)))

    for r in results:
        assert r["success"] is True
        assert r["predicted_class"] in ("Dropout", "Enrolled", "Graduate")


def test_kstar_metrics_are_genuine_holdout():
    metrics = kstar_service.get_metrics()
    assert metrics["is_trained"] is True
    assert metrics["total_test_instances"] == 885
    cm_sum = sum(sum(r) for r in metrics["confusion_matrix"])
    assert cm_sum == 885
    assert 50.0 < metrics["accuracy"] < 80.0


def test_what_if_simulation_and_constraint_check(client):
    base = {
        "Admission grade": 120.0,
        "Age at enrollment": 21,
        "Tuition fees up to date": 0,
        "Debtor": 1,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (approved)": 2,
        "Curricular units 2nd sem (enrolled)": 6,
        "Curricular units 2nd sem (approved)": 1,
        "Curricular units 2nd sem (grade)": 9.0,
    }
    res_ok = client.post(
        "/api/models/what-if",
        json={
            "checkpoint": "semester_2",
            "baseline_features": base,
            "modified_features": {"Tuition fees up to date": 1, "Curricular units 2nd sem (approved)": 5, "Curricular units 2nd sem (grade)": 13.5},
        },
    )
    assert res_ok.status_code == 200
    body = res_ok.get_json()
    assert body["dropout_probability_delta"] < 0
    assert "causal" in body["causal_caution"].lower()

    # Impossible counterfactual: 10 approved out of 6 enrolled
    res_bad = client.post(
        "/api/models/what-if",
        json={
            "checkpoint": "semester_2",
            "baseline_features": base,
            "modified_features": {"Curricular units 2nd sem (approved)": 10},
        },
    )
    assert res_bad.status_code == 422


def test_batch_prediction_csv(client):
    csv_text = (
        "student_code,Admission grade,Age at enrollment,Tuition fees up to date,Curricular units 2nd sem (enrolled),Curricular units 2nd sem (approved),Curricular units 2nd sem (grade)\n"
        "S1,145.0,19,1,6,6,14.5\n"
        "S2,110.0,25,0,6,1,8.0\n"
        "S3,999.0,20,1,6,2,10.0\n"
    )
    data = {
        "checkpoint": "semester_2",
        "model": "auto",
        "file": (io.BytesIO(csv_text.encode("utf-8")), "cohort.csv"),
    }
    res = client.post("/api/models/predict/batch", data=data, content_type="multipart/form-data")
    assert res.status_code == 200
    body = res.get_json()
    assert body["total_rows"] == 3
    assert body["valid_rows"] == 2
    assert body["invalid_rows"] == 1


def test_upload_rejects_bad_schema_and_leaves_benchmark_intact(client):
    bad_csv = b"col_a,col_b\n1,2\n"
    res = client.post(
        "/api/dataset/upload",
        data={"file": (io.BytesIO(bad_csv), "invalid.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 422
    assert len(dataset_service.get_benchmark_dataframe()) == 4424


def test_rbac_security_and_intervention_workflow(client):
    # Unauthenticated blocked
    assert client.get("/api/students").status_code == 401
    assert client.get("/api/interventions").status_code == 401
    assert client.post("/api/admin/thresholds", json={"moderate_risk": 0.3, "high_risk": 0.5}).status_code == 401

    advisor_token = _login(client, "advisor", os.environ.get("DEMO_ADVISOR_PASSWORD", "Advisor@Demo2026"))
    admin_token = _login(client, "admin", os.environ.get("DEMO_ADMIN_PASSWORD", "Admin@Demo2026"))

    # Advisor can access students & interventions, cannot access admin-only endpoints
    res_stu = client.get("/api/students", headers={"Authorization": f"Bearer {advisor_token}"})
    assert res_stu.status_code == 200
    students = res_stu.get_json()["data"]
    assert len(students) >= 10
    assert all(s["is_demo"] is True for s in students)

    assert (
        client.post(
            "/api/admin/thresholds",
            json={"moderate_risk": 0.25, "high_risk": 0.55},
            headers={"Authorization": f"Bearer {advisor_token}"},
        ).status_code
        == 403
    )

    # Create and confirm intervention as advisor
    sid = students[0]["id"]
    res_iv = client.post(
        "/api/interventions",
        json={"student_id": sid, "category": "academic", "action_plan": "Schedule mid-term faculty advising checkpoint."},
        headers={"Authorization": f"Bearer {advisor_token}"},
    )
    assert res_iv.status_code == 201
    iv_id = res_iv.get_json()["data"]["id"]

    res_patch = client.patch(
        f"/api/interventions/{iv_id}",
        json={"advisor_review_status": "confirmed", "intervention_status": "completed", "observed_outcome": "Improved"},
        headers={"Authorization": f"Bearer {advisor_token}"},
    )
    assert res_patch.status_code == 200
    assert res_patch.get_json()["data"]["intervention_status"] == "completed"

    # Admin can access users (without password hash) and thresholds
    res_users = client.get("/api/admin/users", headers={"Authorization": f"Bearer {admin_token}"})
    assert res_users.status_code == 200
    for u in res_users.get_json()["data"]:
        assert "password_hash" not in u


def test_registry_manifest_integrity():
    manifest = registry_service.get_manifest()
    assert "active_models_by_checkpoint" in manifest
    for cp in ["admission", "semester_1", "semester_2"]:
        active_key = manifest["active_models_by_checkpoint"][cp]
        pipe = registry_service.load_verified_pipeline(cp, active_key)
        assert pipe is not None


def test_sha256_tamper_detection_blocks_deserialization(monkeypatch):
    from backend.services import registry_service as reg_mod

    registry_service._model_cache.clear()
    monkeypatch.setattr(reg_mod, "_compute_sha256", lambda _path: "0" * 64)
    with pytest.raises(reg_mod.SecurityError):
        registry_service.load_verified_pipeline("semester_2", "random_forest")
    registry_service._model_cache.clear()


def test_reports_and_compare_student_endpoints(client):
    res_cl_csv = client.get("/api/reports/clustering.csv")
    assert res_cl_csv.status_code == 200
    assert "text/csv" in res_cl_csv.content_type

    res_cmp_csv = client.get("/api/reports/comparison.csv?checkpoint=semester_2")
    assert res_cmp_csv.status_code == 200
    assert "Soft Voting Ensemble" in res_cmp_csv.get_data(as_text=True)

    sample = {
        "Admission grade": 135.0,
        "Age at enrollment": 20,
        "Tuition fees up to date": 1,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (approved)": 5,
        "Curricular units 2nd sem (enrolled)": 6,
        "Curricular units 2nd sem (approved)": 5,
    }
    res_cmp = client.post("/api/models/compare-student", json={"checkpoint": "semester_2", "features": sample})
    assert res_cmp.status_code == 200
    assert len(res_cmp.get_json()["comparisons"]) >= 4

    advisor_token = _login(client, "advisor", os.environ.get("DEMO_ADVISOR_PASSWORD", "Advisor@Demo2026"))
    res_stu = client.get("/api/students", headers={"Authorization": f"Bearer {advisor_token}"})
    sid = res_stu.get_json()["data"][0]["id"]
    res_html = client.get(f"/api/reports/student/{sid}.html", headers={"Authorization": f"Bearer {advisor_token}"})
    assert res_html.status_code == 200
    assert "Student Academic Support Plan Report" in res_html.get_data(as_text=True)

