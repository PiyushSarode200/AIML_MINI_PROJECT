"""
Improved Unsupervised Student Cohort Analysis Service (K-Means + PCA + Validation Metrics).
Strictly saves isolated clustering artifacts under machine-learning/models/clustering/
and never touches supervised classifier scalers or models.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from backend.config import CLUSTERING_MODELS_DIR, DEFAULT_CLUSTERING_FEATURES, TARGET_COLUMN
from backend.services.dataset_service import dataset_service
from backend.services.registry_service import registry_service

os.makedirs(CLUSTERING_MODELS_DIR, exist_ok=True)


class ClusteringService:
    def __init__(self):
        self._lock = threading.Lock()
        self.current_results: Optional[Dict[str, Any]] = None
        self.scaler: Optional[StandardScaler] = None
        self.kmeans: Optional[KMeans] = None
        self.pca: Optional[PCA] = None

    def run_clustering(
        self,
        n_clusters: int = 3,
        features: Optional[List[str]] = None,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        n_clusters = int(n_clusters)
        if n_clusters < 2 or n_clusters > 8:
            raise ValueError("n_clusters must be between 2 and 8.")

        selected_features = features if features and len(features) >= 2 else DEFAULT_CLUSTERING_FEATURES
        df = dataset_service.get_dataframe()

        for f in selected_features:
            if f not in df.columns:
                raise ValueError(f"Feature '{f}' not found in active dataset.")

        X = df[selected_features].dropna().copy()
        valid_idx = X.index
        df_valid = df.loc[valid_idx].reset_index(drop=True)
        X = X.reset_index(drop=True)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

        pca = PCA(n_components=2, random_state=random_state)
        X_pca = pca.fit_transform(X_scaled)
        pca_variance = [float(round(v * 100, 2)) for v in pca.explained_variance_ratio_]

        inertia = float(round(kmeans.inertia_, 2))
        sil_score = float(round(silhouette_score(X_scaled, labels), 4))
        db_score = float(round(davies_bouldin_score(X_scaled, labels), 4))
        ch_score = float(round(calinski_harabasz_score(X_scaled, labels), 2))

        df_clustered = df_valid.copy()
        df_clustered["Cluster_ID"] = labels
        df_clustered["Cluster"] = [f"Cluster {l}" for l in labels]

        total_students = len(df_clustered)
        cluster_distribution = []
        cluster_summaries = {}

        for c_id in range(n_clusters):
            c_name = f"Cluster {c_id}"
            sub = df_clustered[df_clustered["Cluster_ID"] == c_id]
            c_count = len(sub)
            c_pct = round((c_count / max(1, total_students)) * 100, 2)
            cluster_distribution.append({
                "cluster": c_name,
                "cluster_id": c_id,
                "count": c_count,
                "percentage": c_pct,
            })

            stats = {}
            for f in selected_features:
                stats[f] = {
                    "mean": float(round(sub[f].mean(), 2)),
                    "median": float(round(sub[f].median(), 2)),
                    "min": float(round(sub[f].min(), 2)),
                    "max": float(round(sub[f].max(), 2)),
                    "std": float(round(sub[f].std(), 2)) if len(sub) > 1 else 0.0,
                }
            cluster_summaries[c_name] = stats

        # Post-hoc comparison with Target (never used during clustering!)
        cross_tabulation = {}
        if TARGET_COLUMN in df_clustered.columns:
            ct = pd.crosstab(df_clustered["Cluster"], df_clustered[TARGET_COLUMN])
            for c_name in ct.index:
                row_dict = {}
                row_total = int(ct.loc[c_name].sum())
                for target_val in ct.columns:
                    val_count = int(ct.loc[c_name, target_val])
                    row_dict[target_val] = {
                        "count": val_count,
                        "percentage": round((val_count / row_total * 100), 2) if row_total > 0 else 0,
                    }
                cross_tabulation[c_name] = row_dict

        # Descriptive evidence-based cohort naming (avoids circular low/high risk labels)
        interpretations = {}
        for c_name, stats in cluster_summaries.items():
            sem2_app = stats.get("Curricular units 2nd sem (approved)", {}).get("mean", 0)
            sem2_grd = stats.get("Curricular units 2nd sem (grade)", {}).get("mean", 0)
            adm_grd = stats.get("Admission grade", {}).get("mean", 0)
            age_avg = stats.get("Age at enrollment", {}).get("mean", 0)

            if sem2_app < 2.0 or sem2_grd < 6.0:
                cohort_label = "Low Unit-Completion Cohort"
                profile_desc = (
                    f"Cohort exhibits minimal 2nd-semester course approvals (mean {sem2_app}) "
                    f"and low average grade ({sem2_grd}/20), signaling severe engagement or academic barriers."
                )
                badge = "Critical Academic Lag"
            elif sem2_app >= 5.0 and sem2_grd >= 12.0:
                cohort_label = "High Credit-Momentum Cohort"
                profile_desc = (
                    f"Consistent course progression (mean {sem2_app} approved units, {sem2_grd}/20 grade) "
                    f"with strong admission scores ({adm_grd}/200)."
                )
                badge = "Strong Academic Progress"
            elif age_avg >= 28.0:
                cohort_label = "Mature / Non-Traditional Cohort"
                profile_desc = (
                    f"Older student profile (mean age {age_avg} yrs) with partial unit completion "
                    f"({sem2_app} units approved, {sem2_grd}/20 grade)."
                )
                badge = "Moderate / Non-Traditional"
            else:
                cohort_label = "Intermediate / Transitional Cohort"
                profile_desc = (
                    f"Moderate course completion ({sem2_app} units approved, {sem2_grd}/20 grade); "
                    "mixed retention trajectories."
                )
                badge = "Moderate Progress"

            interpretations[c_name] = {
                "cohort_name": cohort_label,
                "academic_profile": profile_desc,
                "badge": badge,
                "avg_admission_grade": adm_grd,
                "avg_sem2_approved": sem2_app,
                "avg_sem2_grade": sem2_grd,
                "avg_age": age_avg,
            }

        # Reproducible stratified visualization sample
        rng = np.random.default_rng(random_state)
        sample_indices = []
        for c_id in range(n_clusters):
            c_indices = df_clustered[df_clustered["Cluster_ID"] == c_id].index.to_numpy()
            sample_size = min(len(c_indices), int(600 / n_clusters))
            if sample_size > 0:
                sampled = rng.choice(c_indices, size=sample_size, replace=False)
                sample_indices.extend(sampled.tolist())

        pca_points = []
        for idx in sample_indices:
            row = df_clustered.loc[idx]
            pca_points.append({
                "student_id": int(idx),
                "pca1": float(round(X_pca[idx, 0], 3)),
                "pca2": float(round(X_pca[idx, 1], 3)),
                "cluster": f"Cluster {int(row['Cluster_ID'])}",
                "cluster_id": int(row["Cluster_ID"]),
                "actual_target": str(row.get(TARGET_COLUMN, "Unknown")),
                "admission_grade": float(row.get("Admission grade", 0)),
                "sem1_approved": float(row.get("Curricular units 1st sem (approved)", 0)),
                "sem2_approved": float(row.get("Curricular units 2nd sem (approved)", 0)),
            })

        # Save into isolated clustering directory (NEVER overwrites supervised artifacts!)
        bundle = {
            "n_clusters": n_clusters,
            "features": list(selected_features),
            "scaler": scaler,
            "kmeans": kmeans,
            "pca": pca,
        }
        joblib.dump(bundle, os.path.join(CLUSTERING_MODELS_DIR, f"runtime_kmeans_k{n_clusters}_bundle.joblib"))

        benchmark = registry_service.get_clustering_benchmark()
        result = {
            "n_clusters": n_clusters,
            "features_used": selected_features,
            "inertia": inertia,
            "silhouette_score": sil_score,
            "davies_bouldin_index": db_score,
            "calinski_harabasz_index": ch_score,
            "explained_variance_pca": pca_variance,
            "cluster_distribution": cluster_distribution,
            "cluster_summaries": cluster_summaries,
            "cluster_interpretations": interpretations,
            "cross_tabulation": cross_tabulation,
            "pca_points": pca_points,
            "total_points_sampled": len(pca_points),
            "total_records": total_students,
            "k_sweep_benchmark": benchmark.get("k_evaluations", []),
        }
        with self._lock:
            self.scaler = scaler
            self.kmeans = kmeans
            self.pca = pca
            self.current_results = result
        return result

    def get_latest_results(self) -> Dict[str, Any]:
        if self.current_results is None:
            return self.run_clustering(n_clusters=3)
        return self.current_results


clustering_service = ClusteringService()
