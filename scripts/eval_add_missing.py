"""Data fix: add LLM sub-industries that are missing from the taxonomy to the
master CSV with all columns filled.

For each (sub_industry, industry) pair used by the 596 eval companies that is
NOT in the taxonomy:
  - sector:     LLM industry -> our sector (majority vote in taxonomy); with
                explicit overrides (gyms/health clubs -> Healthcare, the
                user's decision)
  - industry:   as given by the LLM, or override (Fitness for gyms)
  - sic_code / sic_description: from the most similar existing row (embedding)

Backs up the CSV first. Reindex after: scripts/reindex_taxonomy.py
"""
import csv, json, os, shutil
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(BASE, "dataset", "master_taxonomy_unique.csv")
companies = json.load(open(os.path.join(BASE, "evaluation", "companies.json")))

# ---- user decisions (from the earlier gym/fitness cleanup) ----
SECTOR_OVERRIDE = {
    "country health clubs": "Healthcare",
    "health clubs, gymnasiums & beauty centres": "Healthcare",
}
INDUSTRY_OVERRIDE = {
    "country health clubs": "Fitness",
    "health clubs, gymnasiums & beauty centres": "Fitness",
}

tax_subs = set()
tax_rows = []
with open(CSV, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        s = (row.get("sub_industry") or "").strip()
        tax_subs.add(s.lower())
        tax_rows.append(dict(row))

industry_to_sectors = defaultdict(Counter)
for r in tax_rows:
    ind, sec = (r.get("industry") or "").strip(), (r.get("sector") or "").strip()
    if ind and sec:
        industry_to_sectors[ind.lower()].update([sec])
exact_map = {k: v.most_common(1)[0][0] for k, v in industry_to_sectors.items()}

missing = Counter()
for c in companies:
    sub = (c["llm_sub_industry"] or "").strip()
    ind = (c["llm_industry"] or "").strip()
    if sub and sub.lower() not in tax_subs:
        missing[(sub, ind)] += 1

print(f"missing distinct (sub_industry, industry) pairs: {len(missing)}")

from sentence_transformers import SentenceTransformer
import numpy as np
model = SentenceTransformer(os.path.join(BASE, "models", "all-mpnet-base-v2"))
tax_names = [r["sub_industry"] for r in tax_rows]
tax_vecs = model.encode(tax_names, batch_size=256, show_progress_bar=False)
tax_vecs = tax_vecs / np.linalg.norm(tax_vecs, axis=1, keepdims=True)

new_rows = []
for (sub, ind), cnt in missing.most_common():
    if not ind:
        continue
    sub_l = sub.lower()
    sector = (SECTOR_OVERRIDE.get(sub_l) or exact_map.get(ind.lower()))
    industry = INDUSTRY_OVERRIDE.get(sub_l) or ind
    if not sector:
        vec = model.encode([sub])[0]
        vec = vec / np.linalg.norm(vec)
        best = int(np.argmax(tax_vecs @ vec))
        sector = tax_rows[best]["sector"]
    vec = model.encode([sub])[0]
    vec = vec / np.linalg.norm(vec)
    sims = tax_vecs @ vec
    best = int(np.argmax(sims))
    src = tax_rows[best]
    new_rows.append({
        "sub_industry": sub, "industry": industry, "sector": sector,
        "sic_code": src["sic_code"], "sic_description": src["sic_description"],
        "_src": f"{src['sub_industry']} (cos={sims[best]:.3f})",
    })

print(f"\nrows to add: {len(new_rows)}")
for r in new_rows:
    print(f"  + {r['sub_industry']!r:42} | {r['industry']!r:35} | {r['sector']!r:28} | sic={r['sic_code']} | {r['sic_description'][:38]!r} | via {r['_src']}")

if new_rows:
    shutil.copy(CSV, CSV + ".bak_v2")
    fieldnames = ["sub_industry", "industry", "sector", "sic_code", "sic_description"]
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        for r in new_rows:
            w.writerow({k: r[k] for k in fieldnames})
    print(f"\nAppended {len(new_rows)} rows -> {CSV}")
    print(f"Backup: {CSV}.bak_v2")
    print("Next: .venv/bin/python scripts/reindex_taxonomy.py")
