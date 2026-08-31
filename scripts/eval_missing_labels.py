"""Find LLM sub-industries from the 596 eval set that are MISSING from the
taxonomy, and (sub_industry, industry, sector) rows that our pipeline failed
to predict correctly (predicted sector != LLM-mapped sector)."""
import csv, json, os
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
companies = json.load(open(os.path.join(BASE, "evaluation", "companies.json")))
responses = json.load(open(os.path.join(BASE, "evaluation", "responses_all.json")))

# taxonomy sub-industry names (lowercase) + full rows
tax_subs = set()
tax_rows = []
with open(os.path.join(BASE, "dataset", "master_taxonomy_unique.csv"), newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        s = (row.get("sub_industry") or "").strip()
        tax_subs.add(s.lower())
        tax_rows.append(row)

# LLM industry -> our sector map
industry_to_sectors = defaultdict(Counter)
for r in tax_rows:
    ind, sec = (r.get("industry") or "").strip(), (r.get("sector") or "").strip()
    if ind and sec:
        industry_to_sectors[ind.lower()].update([sec])
exact_map = {k: v.most_common(1)[0][0] for k, v in industry_to_sectors.items()}

print(f"taxonomy rows: {len(tax_rows)}, distinct sub-industries: {len(tax_subs)}")
print(f"eval companies: {len(companies)}")

# 1. LLM sub-industries missing from taxonomy
missing_subs = Counter()
for c in companies:
    sub = (c["llm_sub_industry"] or "").strip()
    if sub.lower() not in tax_subs:
        missing_subs[sub] += 1
print(f"\n== LLM sub-industries NOT in taxonomy: {len(missing_subs)} distinct, {sum(missing_subs.values())} companies ==")
for s, cnt in missing_subs.most_common(25):
    print(f"  {cnt:3d}x  {s}")

# 2. companies where predicted sector != LLM sector (wrong) -- and the LLM label is not in taxonomy
wrong = []
by_domain = {c["domain"]: c for c in companies}
for r in responses:
    dom = r["domain"]
    c = by_domain.get(dom)
    if not c: continue
    llm_sec = exact_map.get(c["llm_industry"].lower(), "?")
    pred_sec = r["prediction"]["sector"]
    if llm_sec != "?" and pred_sec != llm_sec:
        wrong.append((dom, c["llm_industry"], c["llm_sub_industry"], llm_sec, pred_sec))

print(f"\n== sector-wrong companies: {len(wrong)} ==")
# how many of those have their LLM sub-industry missing from taxonomy?
missing_among_wrong = [w for w in wrong if w[2].strip().lower() not in tax_subs]
print(f"   of those, LLM sub-industry missing from taxonomy: {len(missing_among_wrong)}")
for dom, ind, sub, lsec, psec in missing_among_wrong[:20]:
    print(f"   {dom:35} LLM:{ind}/{sub} ({lsec}) -> OURS:{psec}")
