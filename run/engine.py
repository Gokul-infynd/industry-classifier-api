"""
Background engines for the admin panel: the batch processor and the syncer.

Both are daemon threads that read their configuration from the SQLite
settings table on every iteration, so changes made in the Streamlit UI take
effect immediately and all state survives restarts:

  * processor_loop -- while settings.running == 1: fetch one batch from
    `domain_content_staging` (keyset after last_processed_id), POST it to the
    local bulk API, store the results in SQLite, advance the cursor. A failed
    API call does NOT advance the cursor (rows are never lost); an empty
    batch marks the run "completed".
  * syncer_loop -- every 30s checks whether sync_interval_min has elapsed
    since last_sync_at (persisted in SQLite, so the 6h schedule survives
    restarts); when due, pushes every unsynced local row into
    `company_profile_global` matched by src_id.
"""

import threading
import time

import httpx

from . import pg, store


# ---------------------------------------------------------------------------
# Batch processor
# ---------------------------------------------------------------------------

def _classify_batch(rows: list[dict], api_url: str) -> list[dict]:
    """POST one batch to the bulk API. Raises on HTTP/transport failure so the
    caller can leave the cursor untouched and retry."""
    payload = [
        {
            "content": (r.get("content") or r.get("about_content") or "").strip(),
            "include_details": True,
        }
        for r in rows
    ]
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(f"{api_url.rstrip('/')}/classify/bulk", json=payload)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            raise RuntimeError(f"bulk API returned non-list: {type(data).__name__}")
        return data


def processor_loop(interval_sec: float = 1.0) -> None:
    batch_no = 0
    while True:
        cfg = store.get_settings()
        if not cfg["running"]:
            time.sleep(interval_sec)
            continue

        try:
            rows = pg.fetch_batch(cfg["last_processed_id"], cfg["batch_size"])
            if not rows:
                store.set_settings(running=0, status="completed")
                time.sleep(interval_sec)
                continue

            batch_no += 1
            store.set_settings(status=f"running (batch {batch_no})")
            results = _classify_batch(rows, cfg["api_url"])
            counts = store.save_batch(rows, results, batch_no)
            store.set_setting("last_error", "")
        except Exception as exc:  # API down / PG hiccup: retry, never lose rows
            store.set_settings(status=f"error: {str(exc)[:120]}")
            store.set_setting("last_error", str(exc)[:500])
            time.sleep(5.0)

        time.sleep(interval_sec)


# ---------------------------------------------------------------------------
# Syncer (local SQLite -> live company_profile_global)
# ---------------------------------------------------------------------------

def _sync_due(cfg: dict) -> bool:
    if not cfg["last_sync_at"]:
        return True
    try:
        last = time.mktime(time.strptime(cfg["last_sync_at"], "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return True
    return (time.time() - last) >= cfg["sync_interval_min"] * 60


def sync_now() -> dict:
    """Push all unsynced local rows to company_profile_global. Returns a
    summary dict for the UI. Safe to call from the UI thread."""
    rows = store.unsynced_rows(limit=5000)
    updated = no_match = failed = 0
    last_error = ""
    for row in rows:
        try:
            ok = pg.update_profile(
                row["src_id"], row["industry"], row["sub_industry"], row["sector"]
            )
            store.mark_synced(row["id"], ok)
            if ok:
                updated += 1
            else:
                no_match += 1
        except Exception as exc:
            failed += 1
            last_error = str(exc)[:300]

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    result = {
        "rows_attempted": len(rows),
        "updated": updated,
        "no_match": no_match,
        "failed": failed,
        "error": last_error,
        "at": now,
    }
    store.set_settings(
        last_sync_at=now,
        next_sync_at=time.strftime(
            "%Y-%m-%d %H:%M:%S",
            time.localtime(time.time() + store.get_settings()["sync_interval_min"] * 60),
        ),
        last_sync_result=result,
    )
    return result


def syncer_loop(check_every_sec: float = 30.0) -> None:
    while True:
        try:
            cfg = store.get_settings()
            if _sync_due(cfg):
                sync_now()
        except Exception as exc:
            store.set_setting("last_sync_result", f"sync error: {str(exc)[:300]}")
        time.sleep(check_every_sec)


# ---------------------------------------------------------------------------
# Control API used by the Streamlit UI
# ---------------------------------------------------------------------------

def start() -> None:
    store.set_settings(running=1, status="running")


def pause() -> None:
    store.set_settings(running=0, status="paused")


def reset(start_id: int = 0) -> None:
    """Back to the beginning: next run starts from `start_id` (0 => id 1)."""
    store.set_settings(running=0, status="idle", last_processed_id=start_id,
                       last_batch_at="", last_batch_rows=0, last_error="")


# ---------------------------------------------------------------------------
# Thread bootstrap (started exactly once per process)
# ---------------------------------------------------------------------------

_threads_started = False
_threads_lock = threading.Lock()


def ensure_threads() -> None:
    global _threads_started
    with _threads_lock:
        if _threads_started:
            return
        _threads_started = True
        threading.Thread(target=processor_loop, daemon=True, name="batch-processor").start()
        threading.Thread(target=syncer_loop, daemon=True, name="live-syncer").start()
