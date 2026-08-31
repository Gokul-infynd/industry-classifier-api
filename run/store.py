"""
Local SQLite store -- the single source of truth for the admin panel.

Holds:
  * settings (key/value): api_url, batch_size, sync_interval_min, running,
    status, last_processed_id, last_sync_at, next_sync_at, ...
  * companies: every classified company (id, src_id, industry, sub_industry,
    sector, country, meta JSON, sync state).
  * runs: one row per processed batch (for the "recent batches" view).

All access goes through one connection guarded by a lock; WAL mode keeps the
processor / syncer threads and the Streamlit UI from blocking each other.
"""

import json
import os
import sqlite3
import threading
import time

from . import config

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _connect() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        _conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA busy_timeout=10000")
        _init_schema(_conn)
    return _conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key   TEXT PRIMARY KEY,
            value TEXT
        );

        CREATE TABLE IF NOT EXISTS companies (
            id           INTEGER PRIMARY KEY,   -- id from domain_content_staging
            src_id       INTEGER,
            domain       TEXT,                  -- domain_name from staging
            industry     TEXT,
            sub_industry TEXT,
            sector       TEXT,
            country      TEXT,
            meta         TEXT,                  -- JSON: full API response + extras
            status       TEXT DEFAULT 'processed',  -- processed | error
            error        TEXT,
            processed_at TEXT,
            synced       INTEGER DEFAULT 0,     -- 0/1 pushed to company_profile_global
            synced_at    TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_companies_synced ON companies(synced);
        CREATE INDEX IF NOT EXISTS idx_companies_status  ON companies(status);

        CREATE TABLE IF NOT EXISTS runs (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_no     INTEGER,
            started_at   TEXT,
            finished_at  TEXT,
            last_id      INTEGER,
            rows_fetched INTEGER,
            rows_ok      INTEGER,
            rows_error   INTEGER
        );
        """
    )
    # Migration for databases created before the `domain` column existed.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(companies)").fetchall()}
    if "domain" not in cols:
        conn.execute("ALTER TABLE companies ADD COLUMN domain TEXT")
    conn.commit()


# ---------------------------------------------------------------------------
# Settings (key/value)
# ---------------------------------------------------------------------------

def get_settings() -> dict:
    """All settings as a plain dict, with defaults filled in."""
    with _lock:
        conn = _connect()
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
    data = {r["key"]: r["value"] for r in rows}

    defaults = {
        "api_url": config.DEFAULT_API_URL,
        "batch_size": str(config.DEFAULT_BATCH_SIZE),
        "sync_interval_min": str(config.DEFAULT_SYNC_INTERVAL_MIN),
        "running": "0",
        "status": "idle",
        "last_processed_id": "0",
        "last_batch_at": "",
        "last_batch_rows": "0",
        "last_error": "",
        "last_sync_at": "",
        "next_sync_at": "",
        "last_sync_result": "",
        "rows_synced_total": "0",
        "count_cache": "",
    }
    for k, v in defaults.items():
        data.setdefault(k, v)

    return {
        "api_url": data["api_url"],
        "batch_size": int(data["batch_size"]),
        "sync_interval_min": int(data["sync_interval_min"]),
        "running": int(data["running"]),
        "status": data["status"],
        "last_processed_id": int(data["last_processed_id"]),
        "last_batch_at": data["last_batch_at"],
        "last_batch_rows": int(data["last_batch_rows"]),
        "last_error": data["last_error"],
        "last_sync_at": data["last_sync_at"],
        "next_sync_at": data["next_sync_at"],
        "last_sync_result": data["last_sync_result"],
        "rows_synced_total": int(data["rows_synced_total"]),
        "count_cache": data["count_cache"],
    }


def set_setting(key: str, value) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )
        conn.commit()


def set_settings(**kwargs) -> None:
    with _lock:
        conn = _connect()
        for k, v in kwargs.items():
            conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (k, str(v)),
            )
        conn.commit()


# ---------------------------------------------------------------------------
# Companies (local classification results)
# ---------------------------------------------------------------------------

def save_batch(rows: list[dict], results: list[dict], batch_no: int) -> dict:
    """Persist one API response batch. `rows` are the fetched staging rows
    (id/src_id/content/about_content), `results` the bulk API responses in
    the same order. Returns {ok, error} counts.

    `last_processed_id` advances to the highest id in the batch ONLY when the
    API call itself succeeded (callers handle HTTP-level failures separately
    by not calling this at all), so a dead API never loses rows.
    """
    ok = err = 0
    with _lock:
        conn = _connect()
        started = _now()
        for row, resp in zip(rows, results):
            industry = (resp or {}).get("industry") or None
            sub_industry = (resp or {}).get("sub_industry") or None
            sector = (resp or {}).get("sector") or None
            country = ((resp or {}).get("country") or {}).get("name") if (resp or {}).get("country") else None

            meta = {
                "response": resp,
                "domain": row.get("domain_name"),
                "about_content": row.get("about_content"),
            }
            is_error = bool((resp or {}).get("error")) or not resp
            conn.execute(
                "INSERT INTO companies(id, src_id, domain, industry, sub_industry, sector, "
                "country, meta, status, error, processed_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "domain=excluded.domain, industry=excluded.industry, "
                "sub_industry=excluded.sub_industry, sector=excluded.sector, "
                "country=excluded.country, meta=excluded.meta, "
                "status=excluded.status, error=excluded.error, processed_at=excluded.processed_at",
                (
                    row["id"], row.get("src_id"), row.get("domain_name"),
                    industry, sub_industry, sector,
                    country, json.dumps(meta), "error" if is_error else "processed",
                    (resp or {}).get("error") if is_error else None, started,
                ),
            )
            if is_error:
                err += 1
            else:
                ok += 1

        last_id = max(r["id"] for r in rows) if rows else 0
        conn.execute(
            "INSERT INTO runs(batch_no, started_at, finished_at, last_id, "
            "rows_fetched, rows_ok, rows_error) VALUES(?,?,?,?,?,?,?)",
            (batch_no, started, _now(), last_id, len(rows), ok, err),
        )
        conn.execute(
            "INSERT INTO settings(key, value) VALUES('last_processed_id', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(last_id),),
        )
        conn.execute(
            "INSERT INTO settings(key, value) VALUES('last_batch_at', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (started,),
        )
        conn.execute(
            "INSERT INTO settings(key, value) VALUES('last_batch_rows', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(len(rows)),),
        )
        conn.commit()
    return {"ok": ok, "error": err}


def stats() -> dict:
    with _lock:
        conn = _connect()
        processed = conn.execute(
            "SELECT COUNT(*) FROM companies WHERE status='processed'"
        ).fetchone()[0]
        errors = conn.execute(
            "SELECT COUNT(*) FROM companies WHERE status='error'"
        ).fetchone()[0]
        synced = conn.execute(
            "SELECT COUNT(*) FROM companies WHERE synced=1"
        ).fetchone()[0]
        last = conn.execute(
            "SELECT MAX(id) FROM companies"
        ).fetchone()[0]
    return {
        "processed": processed,
        "errors": errors,
        "synced": synced,
        "last_local_id": last,
    }


def rate_stats(window_min: int = 10) -> dict:
    """Processing throughput from the local history (processed_at stamps).

    Live rate = rows written in the last `window_min` minutes divided by the
    actual span of that window (so a just-started run isn't diluted by idle
    time). Overall rate = total rows / total elapsed since the first write.
    Both are reported per minute and per hour.
    """
    now = time.time()
    cutoff = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now - window_min * 60))
    with _lock:
        conn = _connect()
        total = conn.execute(
            "SELECT COUNT(*) FROM companies"
        ).fetchone()[0]
        first_at = conn.execute(
            "SELECT MIN(processed_at) FROM companies"
        ).fetchone()[0]
        recent = conn.execute(
            "SELECT COUNT(*) FROM companies WHERE processed_at >= ?", (cutoff,)
        ).fetchone()[0]
        earliest_recent = conn.execute(
            "SELECT MIN(processed_at) FROM companies WHERE processed_at >= ?",
            (cutoff,),
        ).fetchone()[0]

    def _span_until(ts: str) -> float:
        try:
            return max(1.0, (now - time.mktime(time.strptime(ts, "%Y-%m-%d %H:%M:%S"))) / 60.0)
        except (ValueError, TypeError):
            return 0.0

    live_rate = recent / _span_until(earliest_recent) if earliest_recent else 0.0

    overall_rate = 0.0
    if first_at and total:
        span = _span_until(first_at)
        overall_rate = total / span if span >= 1.0 else 0.0

    return {
        "total": total,
        "recent": recent,
        "rate_per_min": round(live_rate, 2),
        "rate_per_hour": round(live_rate * 60, 1),
        "overall_per_min": round(overall_rate, 2),
        "overall_per_hour": round(overall_rate * 60, 1),
        "first_at": first_at,
    }


def unsynced_rows(limit: int = 2000) -> list[dict]:
    """Processed companies not yet pushed to company_profile_global."""
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT id, src_id, industry, sub_industry, sector "
            "FROM companies WHERE synced=0 AND status='processed' "
            "AND src_id IS NOT NULL ORDER BY id ASC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def mark_synced(company_id: int, updated: bool) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "UPDATE companies SET synced=1, synced_at=? WHERE id=?",
            (_now(), company_id),
        )
        conn.commit()
    if updated:
        with _lock:
            conn = _connect()
            conn.execute(
                "INSERT INTO settings(key, value) VALUES('rows_synced_total', '1') "
                "ON CONFLICT(key) DO UPDATE SET value=CAST(CAST(value AS INTEGER) + 1 AS TEXT)",
            )
            conn.commit()


def recent_runs(limit: int = 10) -> list[dict]:
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def recent_companies(limit: int = 10) -> list[dict]:
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT id, src_id, domain, industry, sub_industry, sector, country, "
            "status, error, processed_at FROM companies ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def clear_companies() -> None:
    with _lock:
        conn = _connect()
        conn.execute("DELETE FROM companies")
        conn.execute("DELETE FROM runs")
        conn.execute("UPDATE settings SET value='0' WHERE key='rows_synced_total'")
        conn.commit()
