"""
Database Migration, Schema Verification, Online Backup, and Recovery Utility.
Uses SQLite's native online backup API to guarantee consistent snapshots even under WAL mode.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sqlite3
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sqlalchemy import inspect

import backend.db_models  # noqa: F401 — register all ORM models on Base.metadata
from backend.config import DATABASE_URL, DEFAULT_DB_PATH, INSTANCE_DIR
from backend.database import Base, engine


def get_active_sqlite_path() -> str:
    if DATABASE_URL.startswith("sqlite:///"):
        return DATABASE_URL.removeprefix("sqlite:///")
    return DEFAULT_DB_PATH


def verify_schema() -> dict:
    Base.metadata.create_all(bind=engine)
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    expected = sorted(Base.metadata.tables.keys())
    missing = [t for t in expected if t not in tables]
    return {"tables_present": sorted(tables), "missing_tables": missing, "schema_valid": len(missing) == 0}


def backup_sqlite_db(source_path: str | None = None, backup_dir: str | None = None) -> str:
    src_path = source_path or get_active_sqlite_path()
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Source database does not exist at {src_path}")
    target_dir = backup_dir or os.path.join(INSTANCE_DIR, "backups")
    os.makedirs(target_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_path = os.path.join(target_dir, f"student_analytics_{ts}.db")

    src_conn = sqlite3.connect(src_path)
    dst_conn = sqlite3.connect(dest_path)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dest_path


def restore_sqlite_db(backup_path: str, dest_path: str | None = None) -> str:
    if not os.path.exists(backup_path):
        raise FileNotFoundError(f"Backup file not found: {backup_path}")
    target_path = dest_path or get_active_sqlite_path()
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    src_conn = sqlite3.connect(backup_path)
    dst_conn = sqlite3.connect(target_path)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return target_path


def main():
    parser = argparse.ArgumentParser(description="Student Analytics Database Administration Utility")
    parser.add_argument("command", choices=["verify", "backup", "restore"])
    parser.add_argument("--file", help="Backup file path (for restore) or backup directory (for backup)")
    args = parser.parse_args()

    if args.command == "verify":
        res = verify_schema()
        print("Schema verification:", res)
        sys.exit(0 if res["schema_valid"] else 1)
    elif args.command == "backup":
        out = backup_sqlite_db(backup_dir=args.file)
        print("Backup created successfully:", out)
    elif args.command == "restore":
        if not args.file:
            print("Error: --file is required for restore.")
            sys.exit(1)
        out = restore_sqlite_db(args.file)
        print("Database restored successfully:", out)


if __name__ == "__main__":
    main()
