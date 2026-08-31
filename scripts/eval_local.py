"""Full-596 local eval: sector accuracy vs LLM-mapped sectors."""
import csv, json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import KeywordExtractor, TaxonomyVectorService, TOP_K_KEYWORDS, TOP_K_VECTOR_MATCHES

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
companies = json.load(open(os.path.join(BASE, "evaluation", "companies.json")))
ext = KeywordExtractor(); vs = TaxonomyVectorService()

industry_to_sectors = defaultdict(Counter)
with open(os.path.join(BASE, "dataset", "master_taxonomy_unique.csv"), newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        ind, sec = (row.get("industry") or "").strip(), (row.get("sector") or "").strip()
        if ind and sec:
            industry_to_sectors[ind.lower()].update([sec])
exact_map = {k: v.most_common(1)[0][0] for k, v in industry_to_sectors.items()}

results = []
for i, c in enumerate(companies, 1):
    kws = ext.extract(c["text"], top_k=TOP_K_KEYWORDS, domain=c["domain"])
    r = vs.classify(kws, top_k=TOP_K_VECTOR_MATCHES)
    llm_sec = exact_map.get(c["llm_industry"].lower(), "Unknown")
    results.append({"domain": c["domain"], "sector_match": llm_sec == r["sector"],
                    "sub_exact": c["llm_sub_industry"].strip().lower() == r["sub_industry"].strip().lower()})
    if i % 150 == 0:
        print(f"  {i}/596", flush=True)

n = len(results)
out = {"config": os.environ.get("EVAL_CONFIG", "?"), "n": n,
       "sector_accuracy": round(sum(1 for r in results if r["sector_match"]) / n, 4),
       "sub_exact_rate": round(sum(1 for r in results if r["sub_exact"]) / n, 4)}
print(json.dumps(out, indent=1), flush=True)
with open(os.path.join(BASE, "evaluation", "local_metrics.json"), "w") as f:
    json.dump(out, f, indent=1)
