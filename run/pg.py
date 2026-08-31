"""
Live Postgres access (data_engine).

Reads batches from `domain_content_staging` (keyset pagination by `id`, which
is correct because ids are sparse -- offset pagination would skip rows) and
pushes classification results back into `company_profile_global` matched by
`src_id` (which has a unique index there).

Every function opens its own short-lived connection: the processor, the
syncer and the Streamlit UI all run in different threads, and psycopg2
connections are not thread-safe.
"""

import psycopg2
import psycopg2.extras

from . import config


def _connect():
    return psycopg2.connect(**config.PG)


def _readonly(cur):
    """Run one read with a sane statement timeout."""
    cur.execute("SET statement_timeout = 60000")


def total_companies() -> int:
    with _connect() as conn:
        with conn.cursor() as cur:
            _readonly(cur)
            cur.execute(f"SELECT COUNT(*) FROM {config.STAGING_TABLE}")
            return cur.fetchone()[0]


def processable_companies() -> int:
    """Rows whose content is usable (the keyset query below filters on it)."""
    with _connect() as conn:
        with conn.cursor() as cur:
            _readonly(cur)
            cur.execute(
                f'SELECT COUNT(*) FROM {config.STAGING_TABLE} '
                f'WHERE "content" IS NOT NULL'
            )
            return cur.fetchone()[0]


def max_staging_id() -> int:
    with _connect() as conn:
        with conn.cursor() as cur:
            _readonly(cur)
            cur.execute(f"SELECT MAX(id) FROM {config.STAGING_TABLE}")
            return cur.fetchone()[0] or 0


def fetch_batch(last_id: int, batch_size: int) -> list[dict]:
    """
    Next batch strictly after `last_id` with usable content, ordered by id.
    Returns list of {id, src_id, domain_name, content, about_content}.
    """
    with _connect() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            _readonly(cur)
            cur.execute(
                f'SELECT id, src_id, domain_name, "content", about_content '
                f'FROM {config.STAGING_TABLE} '
                f'WHERE id > %s AND "content" IS NOT NULL '
                f'ORDER BY id ASC LIMIT %s',
                (last_id, batch_size),
            )
            return [dict(r) for r in cur.fetchall()]


def update_profile(src_id: int, industry: str, sub_industry: str, sector: str) -> bool:
    """
    Push local classification into the live profile table, matched by src_id.
    Updates industry / sub_industry / sector (and touches updated_at). Returns
    True when a row was actually updated, False when no profile matched.
    """
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"UPDATE {config.PROFILE_TABLE} "
                f"SET industry=%s, sub_industry=%s, sector=%s, updated_at=now() "
                f"WHERE src_id=%s",
                (industry, sub_industry, sector, src_id),
            )
            conn.commit()
            return cur.rowcount > 0
