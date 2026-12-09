"""Database connection helpers. Credentials come from environment variables or a .env file in the repository root."""
import os
from pathlib import Path

import psycopg2

ROOT = Path(__file__).resolve().parents[2]


def _load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def connect(dbname):
    _load_env()
    if dbname == "sicdb":
        host = os.environ.get("SICDB_HOST") or os.environ.get("PGHOST", "localhost")
        port = os.environ.get("SICDB_PORT", "1116")
        user = os.environ.get("SICDB_USER") or os.environ.get("PGUSER", "postgres")
        password = os.environ.get("SICDB_PASSWORD") or os.environ.get("PGPASSWORD", "")
    else:
        host = os.environ.get("PGHOST", "localhost")
        port = os.environ.get("PGPORT", "5432")
        user = os.environ.get("PGUSER", "postgres")
        password = os.environ.get("PGPASSWORD", "")
    return psycopg2.connect(
        dbname=dbname,
        host=host,
        port=port,
        user=user,
        password=password,
    )
