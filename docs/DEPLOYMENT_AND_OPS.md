# Deployment, MLOps & Troubleshooting Guide

## 1. Local Development (Windows / Linux / macOS)

### Prerequisites
- **Python 3.10+** (verified on Python 3.13.3)
- **Node.js 18+** (verified on Node 22)
- **Java 17+ JRE** (Windows portable JRE included in `backend/lib/jre/` for local dev; system `java` or OpenJDK 17 used on Linux/macOS/Docker)

### Setup & Verification
```powershell
# 1. Install pinned Python dependencies
pip install -r requirements.txt

# 2. Install frontend packages
npm --prefix frontend install

# 3. Copy environment template (optional overrides)
copy .env.example .env

# 4. Run full automated QA test suite
pytest -v backend/tests backend/test_backend.py

# 5. Run frontend lint & build
npm --prefix frontend run lint
npm --prefix frontend run build
```

### Start Services
Terminal 1 (Backend API):
```powershell
python backend/app.py
```
Terminal 2 (Frontend UI):
```powershell
npm run dev
```

## 2. Reproducible ML Retraining & Validation Pipeline
To regenerate all dataset audits, clustering benchmarks, Weka K-Star models, supervised checkpoint pipelines, and Phase A/B validation diagnostics from scratch (without auto-promoting unverified candidates):
```powershell
python machine-learning/src/eda.py
python machine-learning/src/train_clustering.py
python machine-learning/src/train_kstar.py
python machine-learning/src/train_supervised.py
python machine-learning/src/validate_binary_and_enrolled.py
```

## 3. Database Administration, Online Backup & Recovery
Use [backend/manage_db.py](../backend/manage_db.py) for SQLite WAL-safe verification, snapshots, and point-in-time recovery:
```powershell
# Verify SQLAlchemy schema integrity (expects users, students, academic_records, prediction_logs, interventions, audit_events)
python backend/manage_db.py verify

# Create a consistent online SQLite backup (defaults to backend/instance/backups/)
python backend/manage_db.py backup
python backend/manage_db.py backup --file path/to/backup_dir

# Restore database from a backup snapshot
python backend/manage_db.py restore --file backend/instance/backups/student_analytics_YYYYMMDD_HHMMSS.db
```

## 4. Containerized Production Deployment (Docker Compose)
> **Environment Note**: Docker build/compose execution has not been runtime-verified in this workstation environment because the `docker` CLI/daemon is not installed locally. Validate in CI or on a Docker-enabled host:
```bash
docker compose up --build -d
```
- Frontend Nginx UI + reverse proxy: `http://localhost:8080`
- Backend Gunicorn + OpenJDK 17 API: `http://localhost:5000/api/health`
- Persistent SQLite database stored in Docker volume `backend_instance`.

> **Important Production Checklist**: Set a strong random `SECRET_KEY`, set `DEMO_AUTH_ENABLED=False`, configure real institutional `CORS_ORIGINS`, and migrate `DATABASE_URL` to PostgreSQL for multi-user concurrent deployments.

## 5. Troubleshooting
- **Weka KStar pending**: Ensure OpenJDK 17 is on `PATH` or `backend/lib/jre/bin/java.exe` exists.
- **401 Unauthorized on Student/Admin tabs**: Sign in via the header `Advisor Sign In` button (demo accounts are enabled only when `DEMO_AUTH_ENABLED=True`).
- **Checksum error loading model**: Re-run `python machine-learning/src/train_supervised.py` to regenerate synchronized `.joblib` files and `machine-learning/registry/manifest.json`.
