"""
Pull evaluation companies from company_profile_35k (joined to company_profile
for the actual website text) and save them for the live-API evaluation run.

Picks the richest available text per company: about_content > content >
description > summary. Saves evaluation/companies.json with:
  {id, domain, company_name, llm_industry, llm_sub_industry, text}

Usage: .venv/bin/python scripts/eval_pull_companies.py [n=600]
"""
import json
import os
import sys

import psycopg2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "evaluation")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 600

DB = dict(
    host="141.95.66.37", port=5432, dbname="data_engine",
    user="postgres", password="hiSYr@uG4TrNzMhfKvX6bP", connect_timeout=15,
)

conn = psycopg2.connect(**DB)
cur = conn.cursor()

# Best-available text per 35k company, joined to company_profile by domain.
# content/about_content are the long-form scraped texts our pipeline expects.
# Stratified: cap rows per LLM industry so the evaluation set covers the
# table's industry diversity instead of being dominated by the biggest
# buckets (real estate + civic are ~60% of the table).
PER_INDUSTRY_CAP = int(os.environ.get("EVAL_PER_INDUSTRY_CAP", "40"))
cur.execute("""
    WITH best AS (
        SELECT p35.id, p35.domain_name, p35.company_name,
               p35.industry, p35.sub_industry,
               COALESCE(NULLIF(cp.about_content, ''), NULLIF(cp.content, ''),
                        NULLIF(cp.description, ''), NULLIF(cp.summary, '')) AS best_text
        FROM company_profile_35k p35
        JOIN company_profile cp ON cp.domain_name = p35.domain_name
        WHERE p35.industry IS NOT NULL AND p35.sub_industry IS NOT NULL
          AND COALESCE(NULLIF(cp.about_content, ''), NULLIF(cp.content, ''),
                       NULLIF(cp.description, ''), NULLIF(cp.summary, '')) IS NOT NULL
    ),
    ranked AS (
        SELECT b.*,
               row_number() OVER (PARTITION BY b.industry ORDER BY length(b.best_text) DESC) AS rn
        FROM best b
    )
    SELECT id, domain_name, company_name, industry, sub_industry, best_text
    FROM ranked
    WHERE rn <= %s
    ORDER BY industry
    LIMIT %s
""", (PER_INDUSTRY_CAP, N))

companies = []
seen_domains = set()
for row in cur.fetchall():
    cid, domain, name, ind, sub, text = row
    if domain in seen_domains:
        continue
    seen_domains.add(domain)
    text = (text or "").strip()
    if len(text) < 60:  # too short to be meaningful
        continue
    companies.append({
        "id": cid, "domain": domain, "company_name": (name or "").strip(),
        "llm_industry": (ind or "").strip(), "llm_sub_industry": (sub or "").strip(),
        "text": text[:12000],  # cap: the API has no hard limit, but keep payloads sane
    })
    if len(companies) >= N:
        break

cur.close()
conn.close()

os.makedirs(OUT_DIR, exist_ok=True)
out_path = os.path.join(OUT_DIR, "companies.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(companies, f, ensure_ascii=False, indent=1)

print(f"Pulled {len(companies)} companies -> {out_path}")
from collections import Counter
print("LLM industry distribution (top 15):")
for ind, c in Counter(c["llm_industry"] for c in companies).most_common(15):
    print(f"  {c:4d}  {ind}")
lens = [len(c["text"]) for c in companies]
print(f"text length: min={min(lens)} median={sorted(lens)[len(lens)//2]} max={max(lens)}")
