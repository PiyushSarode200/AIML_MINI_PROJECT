"""
Centralized environment-aware configuration for Student Success Intelligence System.
"""

from __future__ import annotations

import os
import secrets
import sys
from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ML_DIR = os.path.join(BASE_DIR, "machine-learning")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

# Suppress Windows joblib wmic subprocess warning when CPU count is known
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

# Load .env from project root and backend directory if present
load_dotenv(os.path.join(BASE_DIR, ".env"))
load_dotenv(os.path.join(BASE_DIR, "backend", ".env"))

from src.schema import (  # noqa: E402
    CHECKPOINTS,
    DEFAULT_CLUSTERING_FEATURES,
    EXPECTED_FEATURES,
    TARGET_CLASSES,
    TARGET_COLUMN,
)

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
DEFAULT_DATASET_PATH = os.path.abspath(
    os.path.join(BASE_DIR, os.environ.get("DATASET_PATH", "dataset/data.csv"))
    if not os.path.isabs(os.environ.get("DATASET_PATH", "dataset/data.csv"))
    else os.environ["DATASET_PATH"]
)
METADATA_PATH = os.path.join(DATASET_DIR, "metadata.json")
DATA_DICTIONARY_PATH = os.path.join(DATASET_DIR, "data_dictionary.json")
MODELS_DIR = os.path.join(ML_DIR, "models")
CHECKPOINTS_DIR = os.path.join(MODELS_DIR, "checkpoints")
CLUSTERING_MODELS_DIR = os.path.join(MODELS_DIR, "clustering")
REGISTRY_MANIFEST_PATH = os.path.join(ML_DIR, "registry", "manifest.json")
REPORTS_DIR = os.path.join(ML_DIR, "reports")
UPLOAD_FOLDER = os.path.join(DATASET_DIR, "uploads")
INSTANCE_DIR = os.path.join(BASE_DIR, "backend", "instance")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(INSTANCE_DIR, exist_ok=True)

FLASK_ENV = os.environ.get("FLASK_ENV", "production").lower()
DEBUG = os.environ.get("DEBUG", "False").lower() in ("true", "1", "yes")
PORT = int(os.environ.get("PORT", "5000"))

CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    ).split(",")
    if o.strip()
]

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(16 * 1024 * 1024)))  # 16 MB
SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
TOKEN_TTL_SECONDS = int(os.environ.get("TOKEN_TTL_SECONDS", "28800"))  # 8 hours

DEFAULT_DB_PATH = os.path.join(INSTANCE_DIR, "student_analytics.db").replace("\\", "/")
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")

# Configurable dropout risk thresholds (calibrated probabilities 0..1)
RISK_THRESHOLD_MODERATE = float(os.environ.get("RISK_THRESHOLD_MODERATE", "0.30"))
RISK_THRESHOLD_HIGH = float(os.environ.get("RISK_THRESHOLD_HIGH", "0.50"))
DEMO_AUTH_ENABLED = os.environ.get("DEMO_AUTH_ENABLED", "True").lower() in ("true", "1", "yes")
