"""
Admin panel configuration.

Central place for the Postgres connection (the live `data_engine` DB) and the
local SQLite state store used by the batch processor / syncer.

Everything here can be overridden with environment variables so the same code
runs against different environments without editing files:
    PG_HOST / PG_PORT / PG_DB / PG_USER / PG_PASSWORD / PG_SSLMODE
    RUN_DATA_DIR   (where local.db lives; default: <project>/run/data)

Local-testing defaults (the "live" values the user switches to after approval
are edited in the admin panel, not here):
    batch_size          5   (live: 50)
    sync_interval_min   5   (live: 360 = 6h)
    api_url             http://127.0.0.1:8000
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Live Postgres (data_engine) -- see README note about keeping the password
# out of source control in real deployments.
# ---------------------------------------------------------------------------
PG = {
    "host": os.getenv("PG_HOST", "141.95.66.37"),
    "port": int(os.getenv("PG_PORT", "5432")),
    "dbname": os.getenv("PG_DB", "data_engine"),
    "user": os.getenv("PG_USER", "postgres"),
    "password": os.getenv("PG_PASSWORD", "hiSYr@uG4TrNzMhfKvX6bP"),
    # Plain TCP connects instantly; the SSL handshake hangs against this host.
    "sslmode": os.getenv("PG_SSLMODE", "disable"),
    "connect_timeout": int(os.getenv("PG_CONNECT_TIMEOUT", "15")),
}

# ---------------------------------------------------------------------------
# Local SQLite state store (batch cursor, settings, results, sync state).
# Persists across restarts by design.
# ---------------------------------------------------------------------------
DATA_DIR = os.getenv("RUN_DATA_DIR", os.path.join(BASE_DIR, "data"))
DB_PATH = os.path.join(DATA_DIR, "local.db")

# ---------------------------------------------------------------------------
# Defaults (local-testing values; admin panel overrides these per-run).
# The API URL points at the PM2-managed API port (20128) by default.
# ---------------------------------------------------------------------------
DEFAULT_API_URL = os.getenv("RUN_API_URL", "http://127.0.0.1:20128")
DEFAULT_BATCH_SIZE = int(os.getenv("RUN_BATCH_SIZE", "10"))      # 10 items = ~5s per batch (vs 50 = ~25s)
DEFAULT_SYNC_INTERVAL_MIN = int(os.getenv("RUN_SYNC_INTERVAL_MIN", "5"))  # live: 360

# Tables in the live DB.
STAGING_TABLE = "domain_content_staging"
PROFILE_TABLE = "company_profile_global"
