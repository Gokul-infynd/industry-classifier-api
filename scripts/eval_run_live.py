"""
Run the live bulk evaluation: classify evaluation/companies.json against the
production API (https://aiproxy.infynd.com) in batches of 10.

Saves:
  evaluation/responses/batch_001.json ...   one file per batch (raw API response)
  evaluation/responses_all.json            concatenated, aligned to companies.json

Usage:
    .venv/bin/python scripts/eval_run_live.py [--batch 10] [--limit N] [--url https://aiproxy.infynd.com]
"""
import json
import os
import sys
import time
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")
RESP_DIR = os.path.join(EVAL_DIR, "responses")
COMPANIES = os.path.join(EVAL_DIR, "companies.json")

BATCH = 10
LIMIT = None
URL = "https://aiproxy.infynd.com"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")


def post_bulk(items):
    req = urllib.request.Request(
        f"{URL}/classify/bulk",
        data=json.dumps(items).encode(),
        headers={"Content-Type": "application/json", "User-Agent": UA},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def main():
    args = [a for a in sys.argv[1:]]
    batch = BATCH
    limit = LIMIT
    url = URL
    for a in args:
        if a.startswith("--batch="):
            batch = int(a.split("=")[1])
        elif a.startswith("--limit="):
            limit = int(a.split("=")[1])
        elif a.startswith("--url="):
            url = a.split("=")[1]

    with open(COMPANIES, encoding="utf-8") as f:
        companies = json.load(f)
    if limit:
        companies = companies[:limit]

    os.makedirs(RESP_DIR, exist_ok=True)
    print(f"Classifying {len(companies)} companies against {url}, batch size {batch}")

    all_results = []
    t0 = time.time()
    for i in range(0, len(companies), batch):
        chunk = companies[i:i + batch]
        items = [{"content": c["text"], "domain": c["domain"], "include_details": False} for c in chunk]
        for attempt in range(4):
            try:
                resp = post_bulk(items)
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"  batch {i // batch + 1}: retry {attempt + 1} after error: {e}")
                time.sleep(3 * (attempt + 1))
        assert len(resp) == len(chunk), f"batch {i // batch + 1}: got {len(resp)} results for {len(chunk)} items"

        # align results to companies (bulk echoes domain per item)
        for c, r in zip(chunk, resp):
            entry = {**c, "prediction": {
                "sector": r.get("sector"), "industry": r.get("industry"),
                "sub_industry": r.get("sub_industry"),
                "confidence": r.get("confidence"), "ambiguous": r.get("ambiguous"),
                "resolution": r.get("resolution"), "winner_margin": r.get("winner_margin"),
                "error": r.get("error"),
            }}
            all_results.append(entry)

        batch_file = os.path.join(RESP_DIR, f"batch_{i // batch + 1:03d}.json")
        with open(batch_file, "w", encoding="utf-8") as f:
            json.dump([{"company": c["domain"], "response": r} for c, r in zip(chunk, resp)],
                      f, ensure_ascii=False, indent=1)
        print(f"  batch {i // batch + 1:3d}/{(len(companies) + batch - 1) // batch:3d} "
              f"({i + len(chunk)}/{len(companies)}) done")

    with open(os.path.join(EVAL_DIR, "responses_all.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=1)
    print(f"\nDone in {time.time() - t0:.1f}s -> {len(all_results)} results "
          f"(responses/ batch files + responses_all.json)")


if __name__ == "__main__":
    main()
