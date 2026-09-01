"""
Background engines for the admin panel: the batch processor and the syncer.

Both are daemon threads that read their configuration from the SQLite
settings table on every iteration, so changes made in the admin UI take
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

import fcntl
import os
import threading
import time

import httpx

from . import pg, store


# ---------------------------------------------------------------------------
# Batch processor
# ---------------------------------------------------------------------------

_MAX_CONTENT_CHARS = 8000  # Keep HTTP payloads manageable. The first 8K chars
# of a webpage contain the main content (title, meta, headings, body).
# Keyword extraction from the front matter is sufficient for classification.
_MAX_RETRIES = 3
_RETRY_DELAY = 3.0  # seconds between retries for transient errors

_models = None


def _load_models():
    """Lazy-load classification models once in the admin process."""
    global _models
    if _models is not None:
        return _models
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from main import KeywordExtractor, TaxonomyVectorService, detect_countries as _dc, TOP_K_KEYWORDS, TOP_K_VECTOR_MATCHES
    extractor = KeywordExtractor()
    vector_service = TaxonomyVectorService()
    _models = (extractor, vector_service, TOP_K_KEYWORDS, TOP_K_VECTOR_MATCHES, _dc)
    return _models


def _classify_batch_direct(rows: list[dict]) -> list[dict]:
    """Classify a batch of rows directly (no HTTP). Much faster and
    more reliable than going through the API endpoint."""
    extractor, vector_service, top_k_kw, top_k_vec, detect_countries = _load_models()
    results = []
    for r in rows:
        content = (r.get("content") or r.get("about_content") or "").strip()[:_MAX_CONTENT_CHARS]
        domain = r.get("domain_name")
        if not content:
            results.append({
                "domain": domain, "sector": "Unknown", "industry": "Unknown",
                "sub_industry": "Unknown", "confidence": 0.0,
                "ambiguous": True, "error": "'content' must be non-empty.",
            })
            continue
        try:
            kw = extractor.extract(content, top_k=top_k_kw, domain=domain)
            pred = vector_service.classify(kw, top_k=top_k_vec, include_details=False)
            countries = detect_countries(content)
            pred["country"] = countries[0] if countries else None
            pred["countries"] = countries
            pred["domain"] = domain
            results.append(pred)
        except Exception as exc:
            results.append({
                "domain": domain, "sector": "Unknown", "industry": "Unknown",
                "sub_industry": "Unknown", "confidence": 0.0,
                "ambiguous": True, "error": str(exc)[:300],
            })
    return results


def _classify_batch(rows: list[dict], api_url: str) -> list[dict]:
    """Classify a batch. Tries direct in-process classification first
    (fast, no HTTP overhead). Falls back to HTTP bulk API as fallback."""
    try:
        return _classify_batch_direct(rows)
    except Exception:
        pass
    import httpx

    payload = [
        {
            "content": (r.get("content") or r.get("about_content") or "")
            .strip()[:_MAX_CONTENT_CHARS],
            "include_details": False,
        }
        for r in rows
    ]
    url = f"{api_url.rstrip('/')}/classify/bulk"
    last_exc = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            with httpx.Client(timeout=900.0) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, list):
                    raise RuntimeError(
                        f"bulk API returned non-list: {type(data).__name__}"
                    )
                return data
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError,
                httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout) as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_DELAY * attempt)
                continue
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code >= 500 and attempt < _MAX_RETRIES:
                last_exc = exc
                time.sleep(_RETRY_DELAY * attempt)
                continue
            raise
    raise last_exc  # type: ignore[misc]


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
        except Exception as exc:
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
# Control API used by the admin UI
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
# Thread bootstrap
#
# The API now runs as several uvicorn --workers processes, so the engine
# threads (batch processor + syncer) must run in EXACTLY ONE of them --
# otherwise two workers fetch the same staging batch and advance the shared
# cursor against each other (duplicate classification, cursor going
# backwards). A cross-process file lock (flock) elects the single "engine
# leader" per host: the first process to grab the lock runs the threads; the
# others poll and take over only if the leader dies (the kernel releases the
# lock automatically on process death).
# ---------------------------------------------------------------------------

_threads_started = False
_engine_threads_started = False
_threads_lock = threading.Lock()

_ENGINE_LOCK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "run", "data", "engine.lock",
)


def _start_engine_threads_once() -> None:
    """Start processor + syncer exactly once per process (leader only)."""
    global _engine_threads_started
    with _threads_lock:
        if _engine_threads_started:
            return
        _engine_threads_started = True
    threading.Thread(target=processor_loop, daemon=True, name="batch-processor").start()
    threading.Thread(target=syncer_loop, daemon=True, name="live-syncer").start()


def _leader_loop() -> None:
    """Elect the single engine leader and run the engine threads there."""
    try:
        os.makedirs(os.path.dirname(_ENGINE_LOCK_PATH), exist_ok=True)
        lock_fd = open(_ENGINE_LOCK_PATH, "w")
    except OSError:
        # Lockfile unavailable (read-only fs, etc.): run locally like before.
        _start_engine_threads_once()
        return

    while True:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except (BlockingIOError, OSError):
            time.sleep(10)  # leader lives elsewhere; try again shortly

    _start_engine_threads_once()
    # Hold the lock for this process's lifetime. No heartbeat needed: the
    # kernel drops the lock if we die, and a surviving worker picks it up.
    while True:
        time.sleep(60)


def ensure_threads() -> None:
    global _threads_started
    with _threads_lock:
        if _threads_started:
            return
        _threads_started = True
        threading.Thread(target=_leader_loop, daemon=True, name="engine-leader").start()
