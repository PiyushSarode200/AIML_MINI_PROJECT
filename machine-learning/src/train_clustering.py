"""
Reproducible Unsupervised Student Cohort Analysis (K-Means + GMM Benchmark).
Evaluates k=2..8 across Silhouette, Davies-Bouldin, Calinski-Harabasz, Inertia,
and seed stability (Adjusted Rand Index), saving isolated artifacts under models/clustering/.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ML_DIR = os.path.join(BASE_DIR, "machine-learning")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from src.schema import DEFAULT_CLUSTERING_FEATURES, TARGET_COLUMN, normalize_dataframe_columns

DATA_PATH = os.path.join(BASE_DIR, "dataset", "data.csv")
MODELS_DIR = os.path.join(ML_DIR, "models")
CLUSTERING_DIR = os.path.join(MODELS_DIR, "clustering")
REPORTS_DIR = os.path.join(ML_DIR, "reports")
BENCHMARK_OUT = os.path.join(REPORTS_DIR, "clustering_benchmark.json")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    return normalize_dataframe_columns(df)


def compute_seed_stability(X_scaled: np.ndarray, n_clusters: int, seeds: List[int] = [42, 7, 19, 99, 123]) -> float:
    base_labels = KMeans(n_clusters=n_clusters, random_state=seeds[0], n_init=10).fit_predict(X_scaled)
    aris = []
    for s in seeds[1:]:
        lbls = KMeans(n_clusters=n_clusters, random_state=s, n_init=10).fit_predict(X_scaled)
        aris.append(float(adjusted_rand_score(base_labels, lbls)))
    return round(float(np.mean(aris)), 4)


def run_clustering_benchmark(
    features: List[str] = DEFAULT_CLUSTERING_FEATURES,
    k_range: range = range(2, 9),
    random_state: int = 42,
) -> Dict[str, Any]:
    os.makedirs(CLUSTERING_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = load_data()
    X = df[features].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=random_state)
    pca.fit(X_scaled)

    k_metrics: List[Dict[str, Any]] = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        ch = float(calinski_harabasz_score(X_scaled, labels))
        stability_ari = compute_seed_stability(X_scaled, k)

        # GMM comparison at same k
        gmm = GaussianMixture(n_components=k, random_state=random_state, n_init=3)
        gmm_labels = gmm.fit_predict(X_scaled)
        gmm_sil = float(silhouette_score(X_scaled, gmm_labels))

        k_metrics.append({
            "k": int(k),
            "inertia": round(float(km.inertia_), 2),
            "silhouette_score": round(sil, 4),
            "davies_bouldin_index": round(db, 4),
            "calinski_harabasz_index": round(ch, 2),
            "seed_stability_ari": stability_ari,
            "gmm_silhouette_score": round(gmm_sil, 4),
            "gmm_bic": round(float(gmm.bic(X_scaled)), 2),
        })

        # Save dedicated isolated bundle (NEVER touches supervised scaler.joblib!)
        bundle = {
            "n_clusters": int(k),
            "features": list(features),
            "scaler": scaler,
            "kmeans": km,
            "pca": pca,
            "metrics": k_metrics[-1],
        }
        joblib.dump(bundle, os.path.join(CLUSTERING_DIR, f"kmeans_k{k}_bundle.joblib"))

    best_by_sil = max(k_metrics, key=lambda x: x["silhouette_score"])
    benchmark = {
        "features_used": list(features),
        "total_records": int(len(df)),
        "pca_explained_variance_pct": [round(float(v * 100.0), 2) for v in pca.explained_variance_ratio_],
        "recommended_k_by_silhouette": best_by_sil["k"],
        "k_evaluations": k_metrics,
        "methodology_note": "Unsupervised clustering uses strictly academic/enrollment inputs without Target labels. Target cross-tabulation is strictly post-hoc.",
    }

    with open(BENCHMARK_OUT, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)

    return benchmark


if __name__ == "__main__":
    res = run_clustering_benchmark()
    print(f"Clustering benchmark complete on {res['total_records']} records.")
    print(f"PCA 2D explained variance: {res['pca_explained_variance_pct']}% (Total: {sum(res['pca_explained_variance_pct']):.2f}%)")
    for row in res["k_evaluations"]:
        print(
            f"  k={row['k']} | Sil={row['silhouette_score']:.4f} | DB={row['davies_bouldin_index']:.4f} "
            f"| CH={row['calinski_harabasz_index']:.1f} | Stability ARI={row['seed_stability_ari']:.4f} "
            f"| GMM Sil={row['gmm_silhouette_score']:.4f}"
        )
