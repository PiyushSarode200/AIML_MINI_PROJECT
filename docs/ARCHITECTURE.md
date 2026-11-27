# System Architecture & Technical Design

## 1. Architectural Style
The **Student Success Intelligence & Early Warning System (v2.0)** follows a **Modular Monolith Client-Server Architecture** paired with an **Isolated ML Training & Registry Subsystem**:

- **Presentation Tier (`frontend/`)**: React 19 + Vite 5 SPA with route-level lazy loading (`React.lazy`), Recharts visualizations, and Tailwind CSS v4.
- **API & Application Tier (`backend/`)**: Flask 3.1 application factory with versioned REST endpoints (`/api/v1/*` and backward-compatible `/api/*`), Pydantic v2 schema validation, RBAC token authentication, and structured logging.
- **ML Inference & Explainability Tier (`backend/services/`)**: SHA256-verified Scikit-learn `Pipeline` loader (`registry_service.py`), checkpoint-isolated inference engine (`inference_service.py`), cohort-baseline perturbation XAI (`explainability_service.py`), isolated K-Means clustering (`clustering_service.py`), and thread-safe persistent Weka Java bridge (`kstar_service.py` + `WekaBridge.java`).
- **Persistence Tier (`backend/database.py`, `backend/db_models.py`)**: SQLite (WAL mode) via SQLAlchemy 2.0 storing users, clearly labeled demonstration student cohorts, academic checkpoints, prediction audit logs, advisor interventions, and system audit trails.
- **Offline ML Training Pipeline (`machine-learning/src/`)**: Reproducible EDA, deterministic checkpoint feature engineering (`AcademicFeatureEngineer`), algorithm-specific `ColumnTransformer` preprocessing, 5-fold CV hyperparameter tuning, probability calibration, subgroup fairness auditing, and manifest registration.

## 2. Temporal Prediction Checkpoints
To eliminate temporal data leakage, models are separated across three realistic institutional milestones:
- **Stage A (`admission`)**: 24 attributes available at enrollment (prior grades, admission score, demographics, financial standing, macro indicators).
- **Stage B (`semester_1`)**: 30 base attributes + 6 deterministic 1st-semester progression features.
- **Stage C (`semester_2`)**: All 36 base attributes + 19 deterministic semester progression & completion features.

## 3. Security & Responsible AI Controls
- PBKDF2 password hashing and HMAC-SHA256 Bearer tokens (`auth.py`).
- Role-based authorization (`admin`, `advisor`) guarding student records, interventions, model promotion, and risk threshold updates.
- Cryptographic SHA256 verification before deserializing any `.joblib` artifact (`registry_service.py`).
- Strict upload limits (`MAX_CONTENT_LENGTH = 16 MB`) and immediate cleanup of schema-rejected uploads.
- Explicit ethical disclaimers prohibiting automated punitive, admission, grading, or financial decisions.
