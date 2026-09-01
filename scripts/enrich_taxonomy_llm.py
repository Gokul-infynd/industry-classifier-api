#!/usr/bin/env python3
"""
enrich_taxonomy_llm.py
======================
Clean + enrich `dataset/master_taxonomy_unique.csv` using the DeepSeek API
(model: deepseek-v4-flash).

For EVERY row it takes the 4 input columns -- sub_industry, industry, sic_code,
sic_description (everything EXCEPT sector) -- and asks the LLM to:

  1. sector          : map the row to ONE of the 20 available sectors listed in the
                       system prompt, or propose a NEW sector if none of them fits.
  2. sic_code / sic_description : correct them when they are wrong / inconsistent,
                       keep them verbatim when they are fine.
  3. sub_industry / industry    : correct ONLY when clearly wrong or misspelled.
  4. keywords        : exactly 20 short, highly specific keyword phrases for the
                       SUB_INDUSTRY (used later for embeddings / quadrant vector DB).
                       They must be distinctive of the sub-industry -- NOT generic
                       industry words, NOT random.

Model call notes (deepseek-v4-flash is a *reasoning* model, so this matters):
  * `reasoning_effort: "none"` disables the reasoning pass -> direct, fast answers.
  * `response_format: {"type": "json_object"}` requests JSON mode.

Robustness:
  * defensive JSON extraction (markdown fences, prose, truncated JSON, trailing commas).
  * per-row retry: 1 initial attempt + 2 retries with the validation error fed back.
  * network errors are retried independently (do not burn the LLM retry budget).
  * a row that still fails is written with its ORIGINAL values + status=fallback and
    empty keywords, so no row is ever silently dropped.

Output: `dataset/master_taxonomy_enriched.csv` -- one row appended + flushed at a
time (instant per-row persistence). Resume-safe: rows whose `source_row` already
exists in the output are skipped, so you can stop/restart any time.

Columns of the output:
  source_row, sub_industry, industry, sector, sic_code, sic_description,
  keywords (JSON array string), status (ok | fallback)

Usage:
  .venv/bin/python scripts/enrich_taxonomy_llm.py                 # enrich everything (parallel)
  .venv/bin/python scripts/enrich_taxonomy_llm.py --workers 2500  # max concurrency
  .venv/bin/python scripts/enrich_taxonomy_llm.py --limit 50      # only first 50 rows (test)
  .venv/bin/python scripts/enrich_taxonomy_llm.py --offset 1000   # start from row 1000
  .venv/bin/python scripts/enrich_taxonomy_llm.py --only-failed   # re-try status=fallback rows
  .venv/bin/python scripts/enrich_taxonomy_llm.py --dry-run 5     # print prompts, no LLM calls

Parallelism: rows are processed by `--workers` concurrent threads (default 1000).
Rows are written as they complete (out of source order; `source_row` preserves it),
one row flushed at a time. HTTP 429 rate limits are handled with exponential
backoff + jitter, so the run self-throttles if the API pushes back.

Environment overrides:
  DEEPSEEK_API_URL  (default https://api.deepseek.com/chat/completions)
  DEEPSEEK_API_KEY  (REQUIRED -- set it in .env or the environment; never in code)
  DEEPSEEK_MODEL    (default deepseek-v4-flash)
"""

import argparse
import csv
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv

load_dotenv()  # pick up DEEPSEEK_API_KEY etc. from the repo .env (gitignored)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_CSV = os.path.join(BASE_DIR, "dataset", "master_taxonomy_unique.csv")
OUT_CSV = os.path.join(BASE_DIR, "dataset", "master_taxonomy_enriched.csv")

API_URL = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not API_KEY:
    raise SystemExit(
        "DEEPSEEK_API_KEY is not set. Add it to .env (gitignored) or export it "
        "in the environment before running."
    )
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")

NUM_KEYWORDS = 20
MAX_LLM_ATTEMPTS = 3          # 1 initial + 2 retries (per user spec)
MAX_NETWORK_ATTEMPTS = 3      # per LLM attempt, network/HTTP errors only
REQUEST_TIMEOUT = 300         # seconds
MAX_TOKENS = 2000             # plenty for 20 keywords + fields
TEMPERATURE = 0.2
SLEEP_ON_ERROR = 3.0
RATE_LIMIT_BASE_BACKOFF = 2.0  # seconds, exponential per retry (HTTP 429)

OUT_FIELDS = ["source_row", "sub_industry", "industry", "sector",
              "sic_code", "sic_description", "keywords", "status"]

SECTORS = [
    "Agriculture & Farming",
    "Automotive",
    "Construction & Materials",
    "Consumer Goods & Services",
    "Education",
    "Financial Services",
    "Healthcare",
    "Hospitality",
    "Information Technology",
    "Manufacturing & Industrials",
    "Marketing & Advertising",
    "Media, Publishing & Entertainment",
    "Pharmaceuticals & Biotechnology",
    "Professional Services",
    "Public Sector & Government",
    "Real Estate",
    "Retail",
    "Telecommunications",
    "Transportation & Logistics",
    "Utilities & Energy",
]

SECTORS_JSON = json.dumps(SECTORS)

SYSTEM_PROMPT = f"""You are an expert industry-taxonomy analyst for a business classification system. You clean dirty taxonomy rows and assign them to sectors.

AVAILABLE SECTORS — choose the ONE best-matching sector from this exact list:
{SECTORS_JSON}
If NO listed sector fits the row, create a NEW concise sector name (2-4 words, Title Case) instead. Never leave sector empty.

You receive ONE row with exactly these fields: sub_industry, industry, sic_code, sic_description.

Your tasks, in order of importance:
1. sector — assign the best-matching sector from the list above, or a new sector name if none fits.
2. sic_code + sic_description — these often get mixed up in dirty data. If the SIC code does not match its description, or the description is wrong for the sub-industry, correct BOTH to a consistent, plausible UK SIC pair. If they already look right, keep them exactly as given.
3. sub_industry + industry — correct ONLY if clearly wrong, misspelled, or empty. Otherwise keep them verbatim. Do not "improve" or rename correct names.
4. keywords — generate EXACTLY {NUM_KEYWORDS} short keyword phrases (each 2-5 words, lowercase, no punctuation) that are HIGHLY SPECIFIC to the SUB_INDUSTRY. These phrases will be embedded for vector similarity search, so they must be distinctive, concrete and powerful descriptors of the sub-industry's real-world activities, products and services — e.g. for "Medical Billing Service" use "insurance claims processing", "reimbursement coordination", "claim denial appeals". NEVER use generic industry words (like "healthcare services", "general services") and NEVER echo the industry name alone. Do NOT repeat the same keyword twice.

Reply with ONLY valid JSON, exactly this schema — no markdown, no commentary, no extra text:
{{"sub_industry": "...", "industry": "...", "sector": "...", "sic_code": "...", "sic_description": "...", "keywords": ["...", "...", ... exactly {NUM_KEYWORDS} items]}}"""


def build_user_prompt(row):
    return (
        "ROW TO ANALYSE:\n"
        f"sub_industry: {row['sub_industry']}\n"
        f"industry: {row['industry']}\n"
        f"sic_code: {row['sic_code']}\n"
        f"sic_description: {row['sic_description']}\n\n"
        f'Reply with the JSON object ONLY. keywords must have EXACTLY {NUM_KEYWORDS} items.'
    )


class RateLimitError(Exception):
    """Raised when the API returns HTTP 429 (too many requests)."""


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------
def call_llm(user_text: str) -> str:
    """POST to the DeepSeek chat-completions API (deepseek-v4-flash).
    Reasoning disabled (`reasoning_effort: none`), JSON mode requested.
    Raises on HTTP/network failure; caller retries. HTTP 429 -> RateLimitError."""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "reasoning_effort": "none",          # deepseek-v4-flash is a reasoning model
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        API_URL, data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise RateLimitError(f"HTTP 429 (rate limit)") from e
        raise
    if "error" in data:
        raise ValueError(f"API error: {data['error']}")
    text = (data["choices"][0]["message"].get("content") or "").strip()
    if not text:
        raise ValueError("empty response from DeepSeek API")
    return text


# ---------------------------------------------------------------------------
# Defensive JSON parsing (2B models produce messy output even with format=json)
# ---------------------------------------------------------------------------
def extract_json(text: str):
    """Best-effort extraction of a JSON object from model output.
    Returns (parsed_object, error_message_or_None)."""
    if not text:
        return None, "empty model response"
    # 1) try as-is
    try:
        return json.loads(text), None
    except Exception:
        pass
    # 2) strip markdown fences / code blocks
    cleaned = text.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        cleaned = parts[1] if len(parts) >= 3 else parts[0]
        cleaned = cleaned.strip()
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
        try:
            return json.loads(cleaned), None
        except Exception:
            pass
    # 3) slice from first '{' to last '}'
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        sliced = cleaned[start:end + 1]
        try:
            return json.loads(sliced), None
        except Exception:
            pass
        # 4) repair common breakage: trailing commas, unquoted keys, single quotes
        repaired = sliced
        repaired = repaired.replace("'", '"')
        import re
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)          # trailing commas
        repaired = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1"\2":', repaired)  # unquoted keys
        try:
            return json.loads(repaired), None
        except Exception as e:
            return None, f"could not parse JSON: {e}"
    return None, "no JSON object found in response"


def validate_result(obj):
    """Check the parsed object matches the schema. Returns (ok, error)."""
    if not isinstance(obj, dict):
        return False, "response is not a JSON object"
    required = ["sub_industry", "industry", "sector", "sic_code", "sic_description", "keywords"]
    missing = [k for k in required if k not in obj]
    if missing:
        return False, f"missing keys: {missing}"
    for k in ["sub_industry", "industry", "sector", "sic_description"]:
        v = obj.get(k)
        if not isinstance(v, str) or not v.strip():
            return False, f"'{k}' must be a non-empty string"
    v = obj.get("sic_code")
    if not isinstance(v, (str, int)) or str(v).strip() in ("", "nan", "None"):
        return False, "'sic_code' must be a non-empty string/number"
    kws = obj.get("keywords")
    if not isinstance(kws, list) or not kws:
        return False, "'keywords' must be a non-empty list"
    if not all(isinstance(k, str) and k.strip() for k in kws):
        return False, "every keyword must be a non-empty string"
    if len(kws) < NUM_KEYWORDS - 2 or len(kws) > NUM_KEYWORDS + 2:
        return False, f"'keywords' must have ~{NUM_KEYWORDS} items, got {len(kws)}"
    return True, None


def normalize_keywords(kws):
    """Force exactly NUM_KEYWORDS items: trim extras, pad with sub-industry-derived
    variants when the 2B model under-delivered."""
    kws = [str(k).strip() for k in kws if str(k).strip()]
    seen, out = set(), []
    for k in kws:
        key = k.lower()
        if key not in seen:
            seen.add(key)
            out.append(k)
    if len(out) > NUM_KEYWORDS:
        return out[:NUM_KEYWORDS]
    return out


def pad_keywords(kws, sub_industry):
    """Pad a short keyword list to exactly NUM_KEYWORDS with sensible variants."""
    kws = list(kws)
    base = sub_industry.strip().lower()
    variants = [
        base, f"{base} services", f"{base} providers", f"{base} specialists",
        f"{base} contractors", f"{base} consultants", f"{base} suppliers",
        f"{base} solutions", f"{base} management", f"{base} experts",
    ]
    i = 0
    while len(kws) < NUM_KEYWORDS and i < len(variants):
        v = variants[i]
        if v not in [k.lower() for k in kws]:
            kws.append(v)
        i += 1
    while len(kws) < NUM_KEYWORDS:
        kws.append(kws[-1])  # last resort; practically never reached
    return kws[:NUM_KEYWORDS]


# ---------------------------------------------------------------------------
# Row enrichment with retries
# ---------------------------------------------------------------------------
def enrich_row(row, idx):
    """Enrich one source row. Returns (out_dict, status, error_or_None).
    status: 'ok' | 'fallback'."""
    user_prompt = build_user_prompt(row)
    last_error = "unknown error"

    for attempt in range(1, MAX_LLM_ATTEMPTS + 1):
        # network retries (do not consume the LLM retry budget)
        raw = None
        net_err = None
        for net_attempt in range(1, MAX_NETWORK_ATTEMPTS + 1):
            try:
                raw = call_llm(user_prompt)
                net_err = None
                break
            except RateLimitError as e:
                # back off hard on 429: exponential with jitter so parallel
                # workers naturally spread out instead of hammering together
                net_err = e
                backoff = RATE_LIMIT_BASE_BACKOFF * (2 ** (net_attempt - 1)) + random.uniform(0, 1.5)
                time.sleep(backoff)
            except Exception as e:  # other HTTP / timeout / connection errors
                net_err = e
                time.sleep(SLEEP_ON_ERROR)
        if raw is None:
            last_error = f"network failure after {MAX_NETWORK_ATTEMPTS} tries: {net_err}"
            continue

        obj, parse_err = extract_json(raw)
        if parse_err is not None:
            last_error = f"parse error: {parse_err}"
        else:
            ok, verr = validate_result(obj)
            if ok:
                # ---- success: normalize + finalize ----
                kws = normalize_keywords(obj["keywords"])
                if len(kws) != NUM_KEYWORDS:
                    kws = pad_keywords(kws, obj["sub_industry"])
                sic_code = obj["sic_code"]
                sic_code = str(int(sic_code)) if isinstance(sic_code, float) else str(sic_code).strip()
                out = {
                    "source_row": idx,
                    "sub_industry": obj["sub_industry"].strip(),
                    "industry": obj["industry"].strip(),
                    "sector": obj["sector"].strip(),
                    "sic_code": sic_code,
                    "sic_description": obj["sic_description"].strip(),
                    "keywords": json.dumps(kws, ensure_ascii=False),
                    "status": "ok",
                }
                return out, "ok", None
            last_error = f"validation error: {verr}"

        if attempt < MAX_LLM_ATTEMPTS:
            # feed the failure back so the next attempt can fix it
            user_prompt = (
                f"Your previous attempt was REJECTED because: {last_error}\n\n"
                f"Fix it and reply again. The row is:\n"
                f"sub_industry: {row['sub_industry']}\n"
                f"industry: {row['industry']}\n"
                f"sic_code: {row['sic_code']}\n"
                f"sic_description: {row['sic_description']}\n\n"
                f'Reply with ONLY the JSON object; keywords must have EXACTLY {NUM_KEYWORDS} items.'
            )
            time.sleep(1.0)

    # ---- exhausted retries: keep the row with original values ----
    out = {
        "source_row": idx,
        "sub_industry": row["sub_industry"],
        "industry": row["industry"],
        "sector": row["sector"],
        "sic_code": str(row["sic_code"]),
        "sic_description": row["sic_description"],
        "keywords": "[]",
        "status": "fallback",
    }
    return out, "fallback", last_error


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def load_done_set():
    """Row indices already written to the output CSV (resume support).
    Also repairs a trailing partial line left by a killed run."""
    done = set()
    if not os.path.exists(OUT_CSV):
        return done
    # If the file's last line has no trailing newline, a previous run was
    # killed mid-write: truncate the partial line so future appends are safe.
    with open(OUT_CSV, "rb") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(f.tell() - 1)
            if f.read(1) != b"\n":
                pos = f.tell()
                f.seek(0)
                content = f.read()
                cut = content.rfind(b"\n")
                if cut != -1:
                    with open(OUT_CSV, "wb") as fw:
                        fw.write(content[: cut + 1])
                print(f"[repair] truncated partial trailing line in {OUT_CSV}")
    with open(OUT_CSV, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            try:
                done.add(int(rec["source_row"]))
            except (KeyError, ValueError):
                pass
    return done


def main():
    ap = argparse.ArgumentParser(
        description="Enrich taxonomy CSV with deepseek-v4-flash (parallel, resumable)")
    ap.add_argument("--limit", type=int, default=None, help="process at most N rows")
    ap.add_argument("--offset", type=int, default=0, help="start from this source row index")
    ap.add_argument("--only-failed", action="store_true",
                    help="skip rows already status=ok; re-try fallback rows")
    ap.add_argument("--dry-run", type=int, default=0,
                    help="print this many prompts without calling the LLM")
    ap.add_argument("--workers", type=int, default=1000,
                    help="parallel API request concurrency (default 1000; API tolerates ~2500)")
    args = ap.parse_args()

    if not os.path.exists(SRC_CSV):
        sys.exit(f"source CSV not found: {SRC_CSV}")

    with open(SRC_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"source rows: {len(rows)} | model: {MODEL} | api: {API_URL} | workers: {args.workers}")

    if args.dry_run > 0:
        for i in range(args.offset, min(args.offset + args.dry_run, len(rows))):
            print("=" * 100)
            print(f"# source_row={i}")
            print(SYSTEM_PROMPT + "\n\n" + build_user_prompt(rows[i]))
        print("=" * 100)
        print(f"dry-run: printed {args.dry_run} prompt(s), no LLM calls made.")
        return

    done = load_done_set()
    failed_idx = set()
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV, newline="", encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                if rec.get("status") == "fallback":
                    try:
                        failed_idx.add(int(rec["source_row"]))
                    except (KeyError, ValueError):
                        pass
    if args.only_failed:
        # re-process ONLY rows whose last attempt fell back
        todo_idx = [i for i in sorted(failed_idx) if i < len(rows)]
        print(f"only-failed: {len(todo_idx)} fallback row(s) to re-try")
    else:
        todo_idx = [i for i in range(args.offset, len(rows)) if i not in done]
        print(f"resume: {len(rows) - len(todo_idx)} already-done row(s) skipped | {len(todo_idx)} to process")

    if args.limit is not None:
        todo_idx = todo_idx[: args.limit]
        print(f"limit: processing {len(todo_idx)}")

    if not todo_idx:
        print("nothing to do — output already up to date.")
        return

    file_exists = os.path.exists(OUT_CSV) and os.path.getsize(OUT_CSV) > 0
    f_out = open(OUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f_out, fieldnames=OUT_FIELDS)
    if not file_exists:
        writer.writeheader()
        f_out.flush()

    # ---- shared state across worker threads ----
    write_lock = threading.Lock()
    stats_lock = threading.Lock()
    pending = deque(todo_idx)
    n_ok = n_fallback = 0
    n_done = 0

    def safe_write(out):
        with write_lock:
            writer.writerow(out)
            f_out.flush()  # instant per-row persistence

    def record(status, idx, err):
        nonlocal n_ok, n_fallback, n_done
        with stats_lock:
            n_done += 1
            if status == "ok":
                n_ok += 1
            else:
                n_fallback += 1
            if status != "ok":
                print(f"[WARN] row {idx} fell back after {MAX_LLM_ATTEMPTS} attempts: {err}", flush=True)

    def worker():
        while True:
            with stats_lock:
                if not pending:
                    return
                idx = pending.popleft()
            out, status, err = enrich_row(rows[idx], idx)
            safe_write(out)
            record(status, idx, err)

    t_start = time.time()
    last_report = t_start
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(worker) for _ in range(min(args.workers, len(todo_idx)))]
            while True:
                # report progress every 15s while workers run
                time.sleep(15)
                elapsed = time.time() - t_start
                rate_per_min = n_done / elapsed * 60.0
                eta_min = (len(todo_idx) - n_done) / rate_per_min if rate_per_min > 0 else 0
                print(f"[{n_done}/{len(todo_idx)}] ok={n_ok} fallback={n_fallback} "
                      f"| {rate_per_min:.0f} rows/min | eta {eta_min:.0f} min", flush=True)
                if all(f.done() for f in futures):
                    break
    except KeyboardInterrupt:
        print("\ninterrupted — progress saved in output CSV; re-run to resume.")
    finally:
        f_out.close()

    print("-" * 60)
    print(f"done. wrote {n_ok + n_fallback} row(s) -> {OUT_CSV}")
    print(f"  ok={n_ok}  fallback={n_fallback}")
    if n_fallback:
        print("  re-run with --only-failed to retry fallback rows.")


if __name__ == "__main__":
    main()
