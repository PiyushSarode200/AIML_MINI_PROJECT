"""
Automated backend smoke test suite preserving core endpoint contract verification.
Uses an isolated temporary test database so production/dev state is untouched.
"""

import os
import tempfile
import unittest

_TMP_DB_DIR = tempfile.mkdtemp(prefix="aiml_smoke_")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_TMP_DB_DIR, 'smoke.db').replace(chr(92), '/')}"

from backend.app import create_app


class BackendSmokeTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = cls.app.test_client()

    def test_health_endpoint(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["database_connected"])
        self.assertTrue(data["dataset_loaded"])
        self.assertEqual(data["dataset_records"], 4424)

    def test_dataset_summary_and_correlations(self):
        res = self.client.get("/api/dataset/summary")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()["data"]
        self.assertEqual(data["total_records"], 4424)
        self.assertEqual(data["total_features"], 36)
        self.assertIn("Dropout", data["target_distribution"])
        self.assertIn("Graduate", data["target_distribution"])
        self.assertIn("Enrolled", data["target_distribution"])

        corr_res = self.client.get("/api/dataset/correlations")
        self.assertEqual(corr_res.status_code, 200)
        self.assertTrue(len(corr_res.get_json()["data"]) > 0)

    def test_clustering_training_and_results(self):
        res = self.client.post("/api/clustering/train", json={"n_clusters": 3})
        self.assertEqual(res.status_code, 200)
        data = res.get_json()["data"]
        self.assertEqual(data["n_clusters"], 3)
        self.assertIn("silhouette_score", data)
        self.assertIn("davies_bouldin_index", data)
        self.assertIn("calinski_harabasz_index", data)
        self.assertEqual(len(data["cluster_distribution"]), 3)

        res_get = self.client.get("/api/clustering/results")
        self.assertEqual(res_get.status_code, 200)

    def test_kstar_prediction_and_metrics(self):
        res_status = self.client.get("/api/kstar/status")
        self.assertEqual(res_status.status_code, 200)
        self.assertTrue(res_status.get_json()["data"]["is_ready"])

        student_query = {
            "Admission grade": 140.0,
            "Age at enrollment": 19,
            "Curricular units 1st sem (approved)": 6,
            "Curricular units 1st sem (grade)": 14.5,
            "Curricular units 2nd sem (approved)": 6,
            "Curricular units 2nd sem (grade)": 15.0,
            "Tuition fees up to date": 1,
        }
        res_pred = self.client.post("/api/kstar/predict", json=student_query)
        self.assertEqual(res_pred.status_code, 200)
        pred_data = res_pred.get_json()
        self.assertTrue(pred_data["success"])
        self.assertIn(pred_data["predicted_class"], ["Dropout", "Enrolled", "Graduate"])

        res_met = self.client.get("/api/model/metrics")
        self.assertEqual(res_met.status_code, 200)
        met_data = res_met.get_json()["data"]
        self.assertEqual(met_data["total_test_instances"], 885)
        self.assertLess(met_data["accuracy"], 90.0)  # Must never be 100% training leak

    def test_models_comparison_and_prediction(self):
        res = self.client.get("/api/models/comparison")
        self.assertEqual(res.status_code, 200)
        models = res.get_json()["data"]["models"]
        self.assertGreaterEqual(len(models), 4)

        for model_key in ["random_forest", "logistic_regression", "decision_tree", "hist_gradient_boosting"]:
            query = {
                "checkpoint": "semester_2",
                "model": model_key,
                "features": {
                    "Admission grade": 145.0,
                    "Age at enrollment": 19,
                    "Curricular units 1st sem (enrolled)": 6,
                    "Curricular units 1st sem (approved)": 6,
                    "Curricular units 1st sem (grade)": 15.0,
                    "Curricular units 2nd sem (enrolled)": 6,
                    "Curricular units 2nd sem (approved)": 6,
                    "Curricular units 2nd sem (grade)": 15.5,
                    "Tuition fees up to date": 1,
                    "Debtor": 0,
                },
            }
            res_pred = self.client.post("/api/models/predict", json=query)
            self.assertEqual(res_pred.status_code, 200, msg=f"Failed for {model_key}: {res_pred.get_json()}")
            data = res_pred.get_json()
            self.assertTrue(data["success"])
            self.assertIn(data["risk_level"], ["Low", "Moderate", "High"])
            self.assertIn("explanation", data)


if __name__ == "__main__":
    unittest.main()
