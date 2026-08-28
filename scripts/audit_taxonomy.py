"""
Full-dataset audit for wrong/contradictory mappings in the cleaned taxonomy.

Run: .venv/bin/python scripts/audit_taxonomy.py [csv_path]
"""
import csv, re, sys, os
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, "dataset", "master_taxonomy_unique.csv")
rows = list(csv.DictReader(open(path, newline='', encoding='utf-8')))
print(f"=== FULL DATASET AUDIT ({len(rows)} rows, {os.path.basename(path)}) ===\n")

# 1. Sports/fitness/leisure rows: which sector are they in?
print("== 1. Sports/fitness/leisure rows by sector ==")
sec_counts = Counter()
for r in rows:
    blob = (r['sub_industry'] + ' ' + r['industry']).lower()
    if any(w in blob for w in ('sport', 'fitness', 'gym', 'martial', 'boxing', 'yoga', 'swim',
                               'athlet', 'sailing', 'football', 'rugby', 'cricket', 'tennis',
                               'golf', 'cycling', 'dance', 'fishing', 'hunting', 'leisure', 'recreation')):
        sec_counts[r['sector']] += 1
for s, c in sec_counts.most_common():
    print(f"    {c:4d}  {s}")

# 2. sub_industry vs sic_description semantic contradiction (embedding cosine)
#    A row whose own SIC description is semantically unrelated to its name is
#    contradictory ("Boxing / Combat Sports Regulation" + "Veterinary
#    activities" had essentially zero similarity). Cosine >= 0.45 is treated
#    as plausibly related; below is flagged for review.
#    NOTE: this is a *review* list, not a bug list. Terse category names vs
#    verbose SIC descriptions naturally score low ("HGV Drivers" vs "Freight
#    transport by road"), so most flags are benign. The genuinely broken rows
#    are the ones where the description belongs to a different industry
#    entirely -- those were already corrected/dropped by clean_taxonomy.py.
print("\n== 2. sub_industry vs sic_description: LOW semantic similarity (likely wrong SIC) ==")
from sentence_transformers import SentenceTransformer
import numpy as np
model = SentenceTransformer(os.path.join(BASE_DIR, "models", "all-mpnet-base-v2"))
pairs = [(r['sub_industry'].strip(), (r.get('sic_description') or '').strip()) for r in rows]
pairs = [(a, b) for a, b in pairs if a and b]
if pairs:
    vecs = model.encode([a for a, _ in pairs] + [b for _, b in pairs], batch_size=256, show_progress_bar=False)
    V = np.asarray(vecs)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    n = len(pairs)
    sims = (V[:n] * V[n:]).sum(axis=1)
    flagged = [(s, a, b) for s, (a, b) in zip(sims, pairs) if s < 0.45]
    flagged.sort()
    for s, a, b in flagged[:60]:
        print(f"    {s:.3f}  {a!r:55} | {b[:55]!r}")
    print(f"   ({len(flagged)} rows below 0.45, showing first 60)")
else:
    print("   (no rows)")

# 3. Sector-vocabulary anomalies: sector not in the canonical 20
print("\n== 3. Sector not in canonical 20-sector vocabulary ==")
canon = {'Agriculture & Farming','Automotive','Construction & Materials','Consumer Goods & Services',
         'Education','Financial Services','Healthcare','Hospitality','Information Technology',
         'Manufacturing & Industrials','Marketing & Advertising','Media, Publishing & Entertainment',
         'Pharmaceuticals & Biotechnology','Professional Services','Public Sector & Government',
         'Real Estate','Retail','Telecommunications','Transportation & Logistics','Utilities & Energy'}
bad_secs = Counter(r['sector'] for r in rows if r['sector'].strip() not in canon)
for s, c in bad_secs.most_common():
    print(f"    {c:4d}  {s!r}")

# 4. Same sub_industry name across DIFFERENT sectors (classification ambiguity)
print("\n== 4. Same sub_industry name in multiple sectors ==")
from collections import defaultdict
name2sec = defaultdict(set)
for r in rows:
    name2sec[r['sub_industry'].strip().lower()].add(r['sector'].strip())
multi = {k: v for k, v in name2sec.items() if len(v) > 1}
for k, v in sorted(multi.items()):
    print(f"    {k!r:55} -> {sorted(v)}")

# 5. Sector label plausibility spot-check: obvious wrong sector assignments
print("\n== 5. Known-bad sector assignments (grep-based spot check) ==")
BAD = [
    (r'chess', 'Information Technology'),
    (r'caravan.*rental|holiday accommodation', 'Transportation & Logistics'),
    (r'boxing', 'Healthcare'),
    (r'walking / rambling', 'Healthcare'),
]
for r in rows:
    s_l = r['sub_industry'].lower()
    for pat, bad_sec in BAD:
        if re.search(pat, s_l) and r['sector'] == bad_sec:
            print(f"    {r['sub_industry']!r} | {r['industry']!r} | {r['sector']!r} | sic={r['sic_code']}")
