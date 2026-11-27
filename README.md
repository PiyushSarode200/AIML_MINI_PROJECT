# Student Success Intelligence & Early Warning System (v2.0)

> **Status**: Professionally Engineered Full-Stack Educational Decision-Support System  
> **Primary Benchmark**: UCI *Predict Students' Dropout and Academic Success* (4,424 records, 36 features)  
> **Ethical Mandate**: Advisory Decision-Support Only — Requires Human Advisor Review (Non-Automated)

---

## 1. System Overview & Key Capabilities

This platform transforms historical academic, demographic, socioeconomic, and macroeconomic student records into a calibrated, explainable early warning and student support workflow:

- **Multi-Stage Temporal Checkpoints (Zero Future Leakage)**:
  - **Stage A (`admission`)**: 24 attributes available at enrollment.
  - **Stage B (`semester_1`)**: 30 base + 9 deterministic 1st-semester progression features.
  - **Stage C (`semester_2`)**: 36 base + 19 deterministic semester progression features.
- **Scientifically Validated ML Research Pipeline**:
  - Locked Stratified 80:20 holdout evaluation ($N_{\text{test}} = 885$) separated from 5-Fold Stratified CV tuning ($N_{\text{train}} = 3,539$).
  - Algorithm-specific `ColumnTransformer` preprocessing (`OneHotEncoder` with `min_frequency=10`, `StandardScaler` for linear/distance models, native `OrdinalEncoder` for `HistGradientBoosting`), bundled atomically inside every serialized `.joblib` `Pipeline`.
  - Calibrated binary dropout risk probability estimator (`CalibratedClassifierCV`) with configurable Moderate (`0.30`) and High (`0.50`) thresholds.
  - Genuine **Weka K-Star ($K^*$)** executed through a lock-protected persistent `WekaBridge` Java worker (~88 ms per query) with isolated temporary ARFF fallback.
- **Explainable AI (XAI), Safe Abstention & What-If Simulator**:
  - Local counterfactual cohort-baseline perturbation attributions showing exact per-feature Dropout risk shifts, Global Permutation Importance, Error-Analysis & Stage-Progression diagnostics, and Subgroup Fairness Audits.
  - Explicit prediction abstention (`abstained: True`, `"Abstained"`) on single and batch queries when `>85%` of checkpoint features are missing or target-semester progression inputs are absent.
- **Unsupervised Cohort Analytics (K-Means + PCA)**:
  - Evaluates $k=2 \dots 8$ across Silhouette, Davies-Bouldin, Calinski-Harabasz, Inertia, GMM comparison, and seed stability (ARI), with user-selectable clustering feature subsets and side-by-side cohort comparison.
- **Institutional Ingestion, Workflows & Governance**:
  - Configurable institutional column mapper and explicit grade-scale converter (`20_point_native`, `10_point_cgpa`, `100_point_percentage`) via `GET /api/dataset/mapping-template` and batch scoring (`mapping_audit`).
  - SQLite (WAL mode) persistence via SQLAlchemy with `backend/manage_db.py` schema verification & online backup/restore, demonstration institutional cohorts (`DEMO-STU-*`), prediction history & local XAI inspection, observed-outcome accuracy tracking, advisor intervention review, and native PDF (`/api/reports/student/<id>.pdf`) plus HTML-escaped downloadable reports.
  - Role-Based Access Control (PBKDF2 passwords + HMAC-SHA256 Bearer tokens for `advisor` and `admin`), sliding-window login brute-force rate limiting (`429`), model rollback governance, admin user lifecycle management, SHA256 artifact integrity verification, and operational drift/latency monitoring.

---

## 2. Verified Benchmark Performance (Locked 885-Student Holdout Set)

| Checkpoint | Recommended Model (CV-Selected) | Test Accuracy | Balanced Accuracy | Macro F1 | Dropout Recall | Dropout Precision | Brier / ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage A: Admission** | Random Forest | 61.13% | 55.70% | 55.64% | 61.97% | 62.41% | 0.1556 / 0.038 |
| **Stage B: End of Sem 1** | Logistic Regression (Scaled+OHE) | 72.09% | 69.15% | 68.12% | 67.25% | 79.58% | 0.1077 / 0.021 |
| **Stage C: End of Sem 2** | Soft Voting Ensemble | 76.95% | 70.95% | 71.23% | 74.30% | 82.10% | 0.0971 / 0.025 |
| **Stage C: Top Single Model** | Extra Trees Classifier | 78.42% | 69.35% | 70.45% | 77.46% | 82.09% | 0.0970 / 0.029 |
| **Stage C: Weka K-Star** | `weka.classifiers.lazy.KStar` | 65.20% | 56.33% | 56.97% | 52.50% | 71.60% | Holdout Verified |

> **Resolved-Outcomes & Target Validation Diagnostic**: Excluding the censored/in-progress `Enrolled` class (17.95% of dataset), Stage C accuracy on resolved `Dropout` vs `Graduate` outcomes is **82.78%** (binary Dropout vs Graduate ROC-AUC **0.9521**, vs **0.9162** on the full 3-class cohort). Phase B CV check rejected admission `TargetEncoder` (`57.94%` vs `58.62%` Macro-F1) in favor of the stronger v2.0 baseline.
>
> **Verification Status**: `35/35` automated backend & ML tests passing (`pytest -v backend/tests backend/test_backend.py`), `oxlint` 0 warnings / 0 errors, `vite build` clean from deleted `dist/` (`5.30s`), live browser E2E verification passing (`0` console/network errors), `pip check` & 12/12 `requirements.txt` exact pins verified, and runtime performance benchmarked (RSS `298.39 MB` loaded / `350.27 MB` peak, `2,418.6 rows/sec` full 4,424-row batch, `27.4 req/s` WekaBridge 8-worker concurrency). Tracked requirements status recorded in [docs/DEVELOPMENT_TRACKER.md](docs/DEVELOPMENT_TRACKER.md).

---

## 3. Repository Structure

```
d:/AIML PROJECT/
├── backend/
│   ├── app.py                   # Flask factory, security headers, DB init
│   ├── auth.py                  # PBKDF2 hashing & HMAC-SHA256 RBAC tokens
│   ├── config.py                # Environment-driven settings via python-dotenv
│   ├── database.py              # SQLAlchemy engine & SQLite WAL configuration
│   ├── db_models.py             # User, Student, AcademicRecord, PredictionLog, Intervention, AuditEvent
│   ├── schemas.py               # Pydantic v2 input validation schemas
│   ├── java/WekaBridge.java     # Persistent Java worker for fast genuine Weka KStar
│   ├── routes/                  # Modular Blueprints (/api/* and /api/v1/*)
│   ├── services/                # Inference, XAI, Registry, Clustering, Dataset, Student, Monitoring, Reports
│   └── tests/                   # Comprehensive Pytest suite + smoke tests
├── dataset/
│   ├── data.csv                 # Immutable UCI benchmark (4,424 records)
│   └── data_dictionary.json     # Authoritative feature taxonomy & bounds
├── machine-learning/
│   ├── src/                     # Reproducible EDA, features, preprocessing, training & evaluation
│   ├── models/checkpoints/      # Isolated checkpoint pipelines & calibrated risk estimators
│   ├── registry/manifest.json   # SHA256-verified versioned model registry
│   └── reports/                 # dataset_audit.json, clustering_benchmark.json, experiments_report.json
├── frontend/                    # React 19 + Vite 5 + Tailwind v4 + Recharts (code-split via React.lazy)
├── docs/                        # Architecture, Model Cards, Deployment & Institutional Integration guides
├── Dockerfile.backend / Dockerfile.frontend / docker-compose.yml
└── .github/workflows/ci.yml     # Automated pytest, oxlint, and vite build CI
```

---

## 4. Quick Start

See [docs/DEPLOYMENT_AND_OPS.md](docs/DEPLOYMENT_AND_OPS.md) for complete local setup, SQLite backup/recovery, Docker deployment notes, and ML retraining commands.

```powershell
# Install pinned dependencies
python -m pip install -r requirements.txt
npm --prefix frontend install

# Verify DB schema, backend/ML regression suite, and frontend lint/build
python backend/manage_db.py verify
pytest -v backend/tests backend/test_backend.py
npm --prefix frontend run lint
npm --prefix frontend run build

# Run servers (2 terminals)
python backend/app.py
npm --prefix frontend run dev
```

### Measured System Performance Benchmarks (Windows Local Runtime)
- **Process Memory (RSS)**: `76.15 MB` Python baseline -> `188.50 MB` app/dataset init -> `298.39 MB` active checkpoint models loaded -> `350.27 MB` peak under concurrency & full batch load.
- **Single Prediction Latency (with local XAI)**: `admission` `527.62 ms`, `semester_1` `282.37 ms`, `semester_2` `759.33 ms`, `WekaBridge` K-Star `106.35 ms` mean (`114.18 ms` p95).
- **Batch CSV Throughput (`semester_2` active ensemble + calibrated risk)**: `100` rows in `529.40 ms` (`188.9 rows/sec`), `500` rows in `683.01 ms` (`732.1 rows/sec`), `4,424` rows (`4,421` valid + `3` UCI domain-violation rows caught) in `1,829.17 ms` (`2,418.6 rows/sec`, CPU `9,296.88 ms`).
- **8-Worker Concurrency (16 parallel requests)**: `WekaBridge` K-Star `16/16` succeeded in `584.12 ms` (`27.4 req/s`, p50 `263.88 ms`, p95 `313.92 ms`); Python `soft_voting_ensemble` with per-request XAI `16/16` succeeded in `17.17 s` (p50 `8.43 s`, p95 `8.79 s`, reflecting multi-core tree ensemble contention under single-process threading).

Additional documentation:
- [Development Requirements & Traceability Tracker](docs/DEVELOPMENT_TRACKER.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Model Cards & Evaluation](docs/MODEL_CARDS.md)
- [Institutional Integration & Transferability](docs/INSTITUTIONAL_INTEGRATION.md)
- [Deployment, MLOps & Troubleshooting](docs/DEPLOYMENT_AND_OPS.md)

---

## 5. Attribution, Licensing & Third-Party Notices

- **Benchmark Dataset**: *Predict Students' Dropout and Academic Success* (Realinho, Machado, Baptista, & Nunes, 2022; UCI Machine Learning Repository ID 697), distributed under **CC BY 4.0**.
- **Weka Libraries**: `backend/lib/weka.jar` and accompanying Java library JARs are third-party components of the Weka Machine Learning Workbench distributed under the **GNU General Public License (GPL-3.0)**; review GPL compatibility requirements before publishing modified distributions under non-GPL licenses.
- **System Java Portability**: Windows local development optionally uses the local `backend/lib/jre/` portable runtime (`detect_java_executable()` fallback to system `java`), while Docker (`openjdk-17-jre-headless`) and GitHub Actions (`temurin` Java 17) supply Java 17 without committing OS-specific JRE binaries.
- **Academic & Open-Source Stack**: Built with Flask, SQLAlchemy, Pydantic, pandas, NumPy, scikit-learn, SciPy, React, Vite, Tailwind CSS, Recharts, and Lucide Icons.
