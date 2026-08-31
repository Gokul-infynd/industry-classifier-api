"""
Industry Classifier -- Admin Panel (Streamlit).

One screen to operate the whole pipeline:

  * live overview -- total companies in `domain_content_staging` (K/M/B
    formatted), how many are processable, how many were classified locally,
    how many made it to the live `company_profile_global` table.
  * run/pause -- starts the batch processor from `last_processed_id`
    (initially id 1) in batches of `batch_size` (default 5 for local
    testing; switch to 50 when approved). Pausing freezes the cursor;
    resuming continues exactly where it stopped. The cursor lives in SQLite,
    so a server restart changes nothing.
  * sync -- every `sync_interval_min` (default 5 min for local testing; 6h
    when approved) unsynced local results are pushed into
    `company_profile_global` (industry / sub_industry / sector) matched by
    src_id. The schedule is stored in SQLite, so it survives restarts too.

Run:
    .venv/bin/streamlit run run/app.py
"""

import json
import math
import os
import sys
import time

# Streamlit puts the script's own directory (`run/`) on sys.path but not the
# project root, so `from run import ...` fails under `streamlit run` / PM2.
# Bootstrap the project root onto sys.path from __file__ so the app imports
# the same way regardless of how it is launched (shell, PM2, AppTest).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from run import engine, pg, store

st.set_page_config(page_title="Industry Classifier — Admin Panel", layout="wide")

engine.ensure_threads()  # start processor + syncer daemon threads (once)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def fmt_count(n) -> str:
    """24,365,995 -> '24.37M'."""
    if n is None:
        return "–"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def fmt_duration(minutes) -> str:
    """123456 -> '85d 17h 36m'. None/0/invalid -> '–'."""
    if not minutes or not math.isfinite(minutes) or minutes <= 0:
        return "–"
    days, rem = divmod(int(minutes), 1440)
    hours, mins = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours or days:
        parts.append(f"{hours}h")
    parts.append(f"{mins}m")
    return " ".join(parts)


def cached_pg_counts(ttl_sec: int = 900):
    """COUNT(*) on 24M rows is slow -- cache it for a few minutes."""
    cfg = store.get_settings()
    if cfg["count_cache"]:
        try:
            cache = json.loads(cfg["count_cache"])
            if time.time() - cache.get("ts", 0) < ttl_sec:
                return cache.get("total"), cache.get("processable")
        except Exception:
            pass
    try:
        total = pg.total_companies()
        processable = pg.processable_companies()
    except Exception as exc:
        st.error(f"Postgres read failed: {exc}")
        return None, None
    store.set_setting(
        "count_cache",
        json.dumps({"total": total, "processable": processable, "ts": time.time()}),
    )
    return total, processable


STATUS_COLOR = {
    "running": "🟢",
    "paused": "🟡",
    "completed": "🔵",
    "idle": "⚪",
}


# ---------------------------------------------------------------------------
# sidebar -- configuration & controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Configuration")
    cfg = store.get_settings()

    api_url = st.text_input("Bulk API URL", value=cfg["api_url"])
    batch_size = st.number_input(
        "Batch size", min_value=1, max_value=500, value=cfg["batch_size"], step=1
    )
    sync_min = st.number_input(
        "Sync interval (minutes)", min_value=1, max_value=1440,
        value=cfg["sync_interval_min"], step=1,
    )
    if st.button("💾 Save config", width="stretch"):
        store.set_settings(
            api_url=api_url.strip(), batch_size=int(batch_size),
            sync_interval_min=int(sync_min),
        )
        st.success("Saved")
        st.rerun()

    st.divider()
    st.subheader("🕹️ Run control")

    c1, c2 = st.columns(2)
    if c1.button("▶️ Run", width="stretch", type="primary"):
        engine.start()
        st.rerun()
    if c2.button("⏸️ Pause", width="stretch"):
        engine.pause()
        st.rerun()

    if st.button("↩️ Reset from id 1", width="stretch"):
        engine.reset(start_id=0)
        st.rerun()

    clear_confirm = st.checkbox("I want to wipe local results too")
    if st.button("🗑️ Clear local results", width="stretch", disabled=not clear_confirm):
        store.clear_companies()
        st.success("Local results cleared")
        st.rerun()

    st.caption(
        "Batch cursor, schedule and config all live in "
        f"`{store.config.DB_PATH}` — they survive restarts."
    )


# ---------------------------------------------------------------------------
# main area -- live status (auto-refreshes every 5s)
# ---------------------------------------------------------------------------

st.title("🏭 Industry Classifier — Admin Panel")


@st.fragment(run_every="5s")
def status_section():
    cfg = store.get_settings()
    total, processable = cached_pg_counts()
    s = store.stats()

    pill = STATUS_COLOR.get(cfg["status"].split()[0], "🟠") + " " + cfg["status"]
    st.caption(f"Pipeline status: **{pill}** · cursor at `id {cfg['last_processed_id']:,}`")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Companies (staging)", fmt_count(total),
              help="Total rows in domain_content_staging")
    k2.metric("Processable", fmt_count(processable),
              help="Rows with non-null content")
    k3.metric("Processed locally", f"{s['processed']:,}",
              help="Rows classified and stored in local SQLite")
    k4.metric("Errors", f"{s['errors']:,}",
              help="Rows where the API returned an error")
    k5.metric("Synced to live", f"{s['synced']:,}",
              help="Rows pushed into company_profile_global")

    if processable:
        pct = min(100.0, 100.0 * s["processed"] / processable)
        st.progress(pct / 100.0, text=f"Progress: {s['processed']:,} / {processable:,} ({pct:.2f}%)")

    # ---- throughput: speed + ETA for the pending balance -------------------
    rate = store.rate_stats(window_min=10)
    done = s["processed"] + s["errors"]          # rows the cursor already moved past
    remaining = max(0, (processable or 0) - done)
    speed = rate["rate_per_min"]
    eta_min = remaining / speed if speed > 0 else 0.0
    if speed <= 0:                                # idle window: fall back to overall average
        if rate["overall_per_min"] > 0:
            speed = rate["overall_per_min"]
            eta_min = remaining / speed
    speed_label = f"{speed:.1f}/min" if speed > 0 else "—"
    st.caption(
        f"⚡ Speed: **{speed_label}** (≈{speed * 60:.0f}/hr · last 10 min) "
        f"· {rate['recent']} rows in the window · "
        f"overall {rate['overall_per_min']:.1f}/min · "
        f"remaining **{fmt_count(remaining)}** · "
        f"ETA **{fmt_duration(eta_min)}**"
    )

    r1, r2 = st.columns(2)

    with r1:
        st.subheader("🔄 Sync to live DB")
        st.write(
            f"Every **{cfg['sync_interval_min']} min**, local results are pushed "
            "to `company_profile_global` (industry / sub_industry / sector, matched by src_id)."
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Last sync", cfg["last_sync_at"] or "never")
        m2.metric("Next sync", cfg["next_sync_at"] or "—")
        m3.metric("Rows synced", f"{cfg['rows_synced_total']:,}")

        last_res = cfg["last_sync_result"]
        if last_res and isinstance(last_res, dict):
            st.write(
                f"Last result: {last_res['rows_attempted']} attempted → "
                f"{last_res['updated']} updated, {last_res['no_match']} no match, "
                f"{last_res['failed']} failed."
            )
        if st.button("Sync now (manual)", width="stretch"):
            res = engine.sync_now()
            st.success(
                f"Synced {res['updated']} rows ({res['no_match']} no match, "
                f"{res['failed']} failed) at {res['at']}"
            )
            st.rerun()

    with r2:
        st.subheader("🧵 Live run")
        st.write(f"Last batch: **{cfg['last_batch_rows']} rows** at {cfg['last_batch_at'] or '—'}")
        if cfg["last_error"]:
            st.error(cfg["last_error"])
        st.write("Recent batches:")

    batches = store.recent_runs(limit=8)
    if batches:
        st.dataframe(
            [
                {
                    "batch": b["batch_no"],
                    "started": b["started_at"],
                    "last id": b["last_id"],
                    "fetched": b["rows_fetched"],
                    "ok": b["rows_ok"],
                    "errors": b["rows_error"],
                }
                for b in batches
            ],
            width="stretch", hide_index=True,
        )
    else:
        st.info("No batches processed yet — press ▶️ Run.")

    st.subheader("📋 Latest classified companies")
    recent = store.recent_companies(limit=10)
    if recent:
        st.dataframe(
            [
                {
                    "staging id": c["id"],
                    "src_id": c["src_id"],
                    "domain": c["domain"],
                    "sector": c["sector"],
                    "industry": c["industry"],
                    "sub_industry": c["sub_industry"],
                    "country": c["country"],
                    "status": c["status"],
                    "processed_at": c["processed_at"],
                }
                for c in recent
            ],
            width="stretch", hide_index=True,
        )


status_section()
