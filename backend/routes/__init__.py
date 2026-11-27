"""Routes package initialization."""

from backend.routes.admin_routes import admin_bp
from backend.routes.auth_routes import auth_bp
from backend.routes.clustering_routes import clustering_bp
from backend.routes.dataset_routes import dataset_bp
from backend.routes.health_routes import health_bp
from backend.routes.kstar_routes import kstar_bp
from backend.routes.reports_routes import reports_bp
from backend.routes.students_routes import students_bp

__all__ = [
    "admin_bp",
    "auth_bp",
    "clustering_bp",
    "dataset_bp",
    "health_bp",
    "kstar_bp",
    "reports_bp",
    "students_bp",
]
